# DeepSeek-V4.1 two-node: production defaults (P17.2)

From the P17.1 timing campaign (3 interleaved rounds per arm, every arm's tokens checked against its identity's
reference). Code defaults change only what was measured as a gain and is exact; the production identity needs the
deployment's environment (pack paths), listed below.

## Skeleton Thinking

Use `--skeleton-planner-tokens N` at server startup to cap planning on native
and cohort routes. The default is 512, which is capped at
`clamp(max_tokens / 4, 48, 256)`; explicit overrides apply up to half the
request token budget. The planner always uses at most half the request token
budget and falls back to one generation if the outline is unusable. Changing
the cap or retaining the planner hint in section prompts can change generated
tokens.

Skeleton Thinking is opt-in via `strix.skeleton` set to `on` or `auto`.
Native serving (including `--transport single`) uses `--slots` for admission,
the `X-Strix-Http-Slots` header and the status fallback. At least two slots
are required. Check `strix.skeleton` in the final receipt for the decision.
Native device and prefix-cache comparisons are pending.

## Experimental routed rot-lut prefill

Set both ranks identically before startup. Changes to these controls
require a restart. Native bitwise identity and timing are pending.

- `STRIX_ROT_LUT_WMMA_PIPELINE=1` prefetches the next weight panel and
  gives four-way walks wave-private activation planes. The four waves
  read adjacent K groups and transpose them in alternating LDS buffers.
  Default off. Check generated occupancy and spills before device timing.
- `STRIX_ROT_LUT_WMMA_M16=1` selects 16-row HIP integer WMMA tiles for
  grouped walks with at least two lane buckets, including verification.
  Groups longer than 16 repeat weight decoding for the next tile.
  Set to `0` (default) for the original 32-row tiles. With `auto`, each
  launch uses M16 below 16 pair slots per bank expert and M32 otherwise.
  Restart to change the policy. Device compaction can reduce actual occupancy.
- `STRIX_ROT_LUT_WMMA_M16=split-auto` tries split only for compacted walks
  with more than 32 pair slots per bank expert, 2 to 16 lanes and pipeline
  off. Otherwise it selects the same path as `1`. Capacity estimates
  local multiplicity using the fraction of experts resident on this rank.
  Tensor-parallel banks retain the full pair count. This experimental threshold
  has no device qualification.
- `STRIX_ROT_LUT_WMMA_M16=bm64` opts into 64-row compact descriptors
  at every pass size. Each expert descriptor with 1–16 pairs uses M16.
  Descriptors with 17–64 pairs use cooperative HIP integer WMMA unpack
  for eligible Down shapes. Balanced cuts keep larger experts out of
  the short list. Down requires four buckets and a multiple
  of 64 outputs, or two buckets and a multiple of 128 outputs. Gate/up
  and ineligible WMMA walks use M16. The candidate prefetches independently
  of the pipeline switch. Restart to change modes. Device identity and
  performance qualification are pending.
- `STRIX_ROT_LUT_WMMA_M16=bm64-gu` retains the `bm64` descriptor and Down
  policy and adds cooperative gate/up for the same compacted regime.
  Four waves per matrix share the activation tile in passes of up to
  32 rows. With 16 buckets (including 5120 input columns), the block
  requires a multiple of 16 outputs. With four or two buckets it
  requires a multiple of 32 or 64 outputs respectively.
  Other gate/up shapes retain the `bm64` fallback. Restart to switch.
  Native bitwise identity and performance qualification remain pending.
- `STRIX_ROT_LUT_WMMA_M16=split` assigns two waves per K bucket to
  the two halves of a 32-row tile. Both consume a single decoded weight
  panel in LDS. This applies to 2, 4, 8 and 16 lane buckets with pipeline
  off. Other shapes and pipeline mode use the original M32 path. Longer
  groups still need another panel per 32 rows. Compare against `1` and
  `0` with the same window and arithmetic.
- The rotated prompt workspace defaults to 2048 rows when both prompt
  capacity and the MoE chunk admit 4096 rows, otherwise 256 rows.
  `STRIX_ROT_LUT_PREFILL_ROWS` accepts 256, 512, 1024, 2048 or 4096.
  The memory estimate uses the same limit. This can
  increase peak memory or reduce the admitted prompt capacity. Set to `256`
  to restore the original bound. The startup line `ds41 rot-lut prefill`
  reports the allocated workspace rows and the separate MoE chunk. Leave
  the MoE chunk automatic for D1. An explicit 4096-row chunk fails its
  `moe-window` check even though automatic mode also resolves to 4096.
  Check the request route after both ranks vote.

With full external coverage the automatic joint pass requires at most
1024 combined peer and local layer rows and must fit the bank and task
window. Wider layers send peer half sums before processing local rows.
`STRIX_DS41_PREFILL_JOINT=1` requests a joint pass subject to capacity.
Set it to `0` to restore the ordinary prompt and layer threshold policy. Raw slots use the inactive residual when possible,
then the compact layer arena. Startup reports net slot bytes saved against a
separate allocation and the bytes deferred until group flash attention runs.
The group admission estimate still reserves all members.

`STRIX_DS41_K2_DIRECT_R1=1` skips route planning for single-row HIP K1/K2 expert calls.
The direct schedule uses the same unweighted raw slots and ascending split reduction.
Default off pending device bitwise and timing checks. Restart to change the setting.

HIP K1/K2 decode and verify chunks (up to eight rows per expert) stream each wave's
weight ring without draining it: the ring is issued before the LDS input staging, the
barrier orders LDS only and every slot is reissued after use. The input transform issues
its loads together. Every split partial keeps its one-split chain and the finishes are
unchanged, so the outputs are bitwise those of the previous schedule. Two launch-geometry
options keep those bits and are off by default pending device timing:
`STRIX_DS41_K2_GATE_GROUP=2` or `4` streams that many consecutive gate/up splits per wave
(one partial per split), and `STRIX_DS41_K2_TIGHT_CHUNKS=1` launches at most one chunk slot
per routed entry instead of the general chunk bound. Restart to change either setting.

Single-node HIP trellis prefill requests 512 rows by default.
`STRIX_DS41_K2_PREFILL_ROWS` sets the requested limit from 64 to 2048.
Restart to change it. Prompt capacity, the MoE window and available memory
can reduce it. The startup line reports the admitted width. Use 64 for the
reference comparison. Scalar passes retain eight-row expert tiles.

On gfx1151 FAST or TURBO, `STRIX_DS41_K2_PREFILL_WMMA=1` opts into
`k21-wmma-f16-v2` and requests 2048 rows unless the row limit is set.
Passes of at least 16 rows run the FP16 WMMA prompt form of the shared
trellis family: each row's gate and up inputs are transformed once, and every
gate, up and down sum is one full-K FP32 accumulation over expert chunks of up
to 64 rows (zero-padded 16-row tiles). The SwiGLU and output finishes run in
the same kernels, so there are no split partials: the pass workspace at 2048
rows is 308,342,272 bytes instead of 4,687,211,776. This changes reduction
order. A row's sums use only its own inputs; the device test checks that its bits
do not depend on which rows share its expert chunk.
Shorter passes use scalar arithmetic. Restart with the switch unset or set to
0 to restore the scalar path. Device parity, quality and throughput checks are
pending.

Split prefill stages the signed rotated A8 input before the shared expert.
The gather carries one FP32 step per 64 codes plus route IDs and weights.
When all layers use external banks, a requested joint pass must fit the
private window and the task chunk. Otherwise peer and own rows run separately.
Both forms write down projections to the original route slots before reduction.
With `STRIX_DS41_ROT_LUT_REUSE_ROUTES=1`, the untiled dot4 walk can borrow
the batch CSR below 64 rows. BM64 can reuse the same row and slot arrays
at larger batch sizes and derive its descriptors and M16 list on device.
Tile selection leaves the reduction order intact.

### Routed D1 and replay benchmark

For a fresh, single-sequence prompt with routed rot-lut layers, start
both ranks with `--profile fast --allow-pending` to test D1 and bounded
decoder replay of 512 rows from 2,048 through 12,288 tokens. The ordinary
FAST bands remain 4,096 through 32,768 for D1 and 8,128 through 8,192
for replay. Outside those bands the trial cells are unqualified.
Omit `--allow-pending` to restore the normal bands. EXACT is unchanged.

Both ranks must admit the complete prompt and composition. Size the
prefill piece for the full input, disable prefix reuse for timing and
check the reported `d1+r512` route. Snapshots, resumed prompts and a
drafter seed wider than the replay bound can prevent replay. Explicit
arithmetic overrides can bypass profile admission.

## Experimental batch decode projections

`STRIX_DS41_ROT_LUT_DENSE6=1` lets the HIP batch server use the integer
rot-lut6 overlay in FAST or TURBO. Restart both ranks. Default off.
`STRIX_HYBRID_ROT_LUT_ROLES` selects `dense` and/or `shared-expert`.
The loader checks the following groups independently per active GGUF layer.

| Role | Required matrices | Input and output |
| --- | --- | --- |
| dense | `attn_q_a`, `attn_kv` | Full hidden input (one shared A8 pack) to query rank and one KV head |
| shared-expert | `ffn_gate_shexp`, `ffn_up_shexp`, `ffn_down_shexp` | Shared A8 pack for gate and up, fused model-clamped FP32 SwiGLU into A8 for down |

Missing, non-six-bit or shape-incompatible members keep the whole group
on its incumbent path. With `STRIX_DS41_BATCH_SHARED=split`, both ranks
use native shared weights. Each reads half the gate/up rows and the matching
half of every down row. Rotated shared weights require the full input.
Each rank adds its local shared result to its routed partial before the
existing half-sum exchange. Only `R * H` floats travel per rank per layer.
The opt-in identity `ds41-shared-k2-v1` changes the down reduction and sums
`(routed0 + shared0) + (routed1 + shared1)`. The replicated modes retain
their arithmetic. Device fidelity and throughput remain unqualified.

Batch DENSE6 uses one `rows_valu` group for up to eight rows.
`STRIX_DS41_ROT_LUT_DENSE6_MAX_ROWS` can lower that limit. Unset, zero
and values above eight resolve to eight. Wider steps use the resident
incumbent projections for the entire step. A trellis
configuration disables both groups. The grouped or partitioned projections
`q_b`, `o_a` and `o_b`, compressor, indexer and drafter are unchanged.
Device prefill keeps its own weights. The overlay increases residency by
the selected matrices, input packs
and two intermediate FP32 buffers (`2 * W * I` floats) for shared experts.
The server records the effective sites, split mode, row cap and pack
digest in rank agreement and cache identity. This changes logits and needs
a quality gate and measured gain before promotion.

### Onfly U6 dense weights (`--dense-u6-onfly`, `STRIX_DS41_DENSE_U6`)

`STRIX_DS41_DENSE_U6=1` (serve: `--dense-u6-onfly`) requantizes the dense Q8_0
sites of a native checkpoint at load into 6.5 bpw U6 rows: `attn_q_a`,
`attn_kv`, `attn_q_b`, `attn_output_a`, `attn_output_b` and
`ffn_{gate,up,down}_shexp`. `=head` (`--dense-u6-onfly=head`) also converts
`output.weight`, which the drafter head reads too. Default `0`: no tensor is
converted and every load and kernel is unchanged. `STRIX_DS41_BASELINE=1`
resolves it off. Restart both ranks.

The requantizer `ds41-dense-u6-rtn-v1`
([strix/ds41_packed.hpp](../../../include/strix/ds41_packed.hpp),
binding [strix/ds41_dense_u6.hpp](../../../include/strix/ds41_dense_u6.hpp))
copies a block whose codes already lie in [-32, 31] bit for bit. Other blocks
get a new f16 scale `d * amax / s`, with `s` in {31, 31.5, 32, 30.5, 30}
chosen by least squared error, and codes rounded and clamped to [-32, 31]. The
result is packed with the same `pack_rows` U6 layout as a six-bit overlay, so
decode reads it through the existing `packed = 6` site kernels (`q8_0_a8` and
`rn_wide`). Both `BatchForward` and `DeviceForward` bind it. A tensor that an
overlay already supplies (for example an auto-discovered `c-u6` overlay) keeps
the overlay's form. The importance-weighted offline overlay
(`requant.py --spec attn=u6,sh=u6`) is the calibrated alternative. The converted
tensors are not lent to the device prefill, which loads its own Q8_0 copies, so
device prompt windows keep their bits. The load prints one `dense u6 onfly`
line with the tensor count, the bytes before and after, the share of
requantized blocks and the relative RMS weight error. The weight identity
(`hybrid_head_identity`, which feeds the rank agreement, the execution
identity and the prefix-cache namespace) gains `;ds41-dense-u6-rtn-v1`
(`+head`).

This option changes bits. The quality gate has not been run and no device
timing exists, so it is unqualified and opt-in only.

### Dense 4.5 bpw overlay (CB4 / LM4) for revision-tagged checkpoints

The dense trunk (`attn_q_a`, `attn_kv`, `attn_q_b`, `attn_output_a`,
`attn_output_b`, `ffn_{gate,up,down}_shexp`, and `output.weight`) can be
packed to 4.5 bpw CB4 (18 bytes per 32 weights, per-tensor 16-entry int8
codebook) via `tools/ds41_requant/requant.py`:

```bash
python3 tools/ds41_requant/requant.py MODEL.gguf c-lm4-1214.gguf \
  --identity ds41-1214-lm4-v1 \
  --spec "attn=lm4,sh=lm4,head=u6" \
  --jobs 16
```

`requant.py` automatically copies `general.source.revision` from `MODEL.gguf`
(overridable via `--source-revision`) and writes both `general.source.revision`
and `ds41.requant.source_revision` so checkpoint-revision checks admit the
overlay only for its matching checkpoint. Automatic discovery checks `c-u6-1214.gguf` before
`c-u6.gguf` for revision 1214. The 4.5 bpw LM4, NL4 and CB4 packs require
an explicit `STRIX_DS41_OVERLAY` on every tier pending quality qualification.
The separate BatchForward rot-lut dense binding requires six-bit sites.
`STRIX_DS41_BATCH_PACKED=0` disables the default packed batch layout.

## Code defaults (unset = on)

| setting | default | off | effect (P17.1 campaign) |
|---|---|---|---|
| `STRIX_DS41_PREPARED_LOAD` | discover exact matching per-node pack ([layout and preparation](prepared-load.md)) | `=0`; explicit directory overrides discovery | R1 tokens identical; default discovery vs `=0` whole-run wall -22.1 s mean (66.0 -> 43.8 s; explicit directory -20.6 s), fresh-process ABBA x2, two Strix Halo nodes, production identity, TP packed accepted on both ranks (72 GiB/node) |
| step rows (`[drafter.policy] default_rows` in the model TOML) | 8 rows per `BatchForward` step over every request (one request's segment, a DSpark window included, stays at 8); `forward_rows = 16` is the widest qualified step ([explicit widths](batch-rows16.md)) | `STRIX_DS41_BATCH_ROWS16=1` (16 rows) | 16 rows: bit-exact, served C8 FAST about 3 % slower (the drafter runs for all eight requests, few windows bought); B=1 equal |
| `STRIX_DS41_BATCH_SEGMENTS` | on (any step row count) | `=0` | batch N=8 +9 % |
| `STRIX_DS41_TP_DOWN` | on (the expert-TP down, width 1152 only) | `=0` | R6 window -3 %, batch N=8 +1.6 % |
| `STRIX_DS41_TP_DOWN_MAX_ROWS` | 0 (uncapped) | `=0` | 1–64 inclusive launch row limit. With 6, R6 remains eligible and R8/R16 use the ordinary down path. The TP_DOWN off switch wins. |
| `STRIX_DS41_EXPERT_ROWS` | on: routed IQ2_XXS gate/up and Q2_K down hold every weight group of a wave in registers across the staged-row parts | `=0` | same bits (rank in-process ABA, both ranks: R1 tokens + logits slice, window tokens, attention state). EP decode (the serve identity): R1 -0.16 % [-0.060, -0.031 ms], R6 -1.43 % [-1.001, -0.524 ms], 4/4 faster; expert-TP decode: R1 +0.03 % (neutral), R6 -0.39 % (3/3 faster) |
| `STRIX_DS41_SERVE_SCHED` | `interleave` | `=off` | 8K prompt under load: decode stall <= 1 s instead of ~13 s (its own TTFT about doubles) |
| serve `--dspark-ranks` | 2 (a drafter on each rank) | `--dspark-ranks 1` | |
| serve `--dspark-max-inflight` | the requests that can hold their row plus a draft in one step (`serve::drafting_lanes`: 8 at 16 rows, 4 at 8) | `N`, or `0`: always draft | at 8 rows the incumbent cap of 4 (C1..C4 +19..+76 %) |
| batch app `--draft-ranks` | 2 | `--draft-ranks 1` | |
| `STRIX_DIST_USB4_EAGER` | 65536 (P17.3) | `=0` | R1 decode +2.8 %, R6 / batch equal |
| `STRIX_XPORT_DECODE_EAGER` | on: the decode Channel's frames up to its capacity (cap 1 MiB) take the eager loop (agreed by both ranks; printed as `eager=on` in the `ds41 decode xport` line) | `=0` | batch tool, Q2 file without the dense overlay, strict ABAB 2 pairs, ids equal: N1 38.26 -> 37.96, N4 57.20 -> 56.84, N8 78.23 -> 77.69 ms/step |
| `STRIX_DISPATCH_KEEPALIVE_US` | 40: a doorbell every 40 us on a private stream while a decode / verify step is in flight (printed as `ds41 dispatch keepalive: period=40us (default)` at load); the dispatch after a long kernel no longer waits 4.5-9 us | `=0` | batch tool, Q2 file without the dense overlay, ids equal on both ranks in every arm: off / 25 / 40 / 60 us, 2 rounds: N1 37.67 / 36.68 / 36.66 / 36.80, N8 76.81 / 76.22 / 75.86 / 76.27 ms/step |
| `STRIX_DS41_LATE_HC_LAYERS` | `all` (P17.5): the attention site's hc mixes run during the o_b exchange (not with `STRIX_DS41_BATCH_PREFETCH`) | `=none` | R1 -0.2 ms, R6 -0.35 ms, batch (no prefetch) N=2/4/8 -1.5/-0.7/-0.6 ms/step; bitwise |
| `STRIX_DS41_PREFILL_FINAL_KV` | `all` (P17.5): row-split prefill owners send the final ring / compressed entries (+ ratio-2 carry) instead of FP32 K/V and compressor inputs | `=none` | 8K prefill +1.8 % (714.9 -> 729.4 tok/s); prefill --reference bitwise, decode continuation identical |
| `STRIX_DIST_STAGING` | `fused` (P17.4): the TP o_b product writes the pinned send buffer, the add reads the pinned receive buffer (host-path routes) | `=copy` | R1 -0.2..-0.4 ms/token, batch N=1..2 -0.25 ms/step, R6 / N=8 equal; bitwise in layouts 1 and 2bq |
| `STRIX_DS41_EXPERT_TP`, `EXPERT_SLOTS`, `ROUTES_FAST`, `F16_PAIR` | on (P16) | `=0` | |

The server's device prefill borrows the batch forward's expert partition.
It defaults to EP. With `STRIX_DS41_EXPERT_TP=1` both phases use TP and
the duplicated boundary block. A conflicting `STRIX_DS41_PREFILL_EXPERT_TP`
value fails before placement. Shared tensors must match the rank, world,
split axis, row order, packing and byte count. A standalone prefill can
select its own partition.

Every distributed prefill votes on `STRIX_DS41_PREFILL_LEASE` while the
communicator owns the transport. If either side declines, both continue
on the communicator. Reuse requires two persistent votes and matching
resident generations. Each new pair uses a fresh generation. A stale
round or invalid offer fails before the transport changes hands.

Steps of 9–16 rows are compared per request with its lone run (tokens, rank-local
logits digests, final state) in the two-node identity receipt of the integration.
Launch-splitting kernel coverage does not establish this gate. Per-rank
token-stream checksums are diagnostic only: they omit row/slot identity and step
boundaries, can collide, and do not replace complete exactness comparisons.

## Native HIP expert memory

With `--native-experts`, `STRIX_DS41_UMA_RESERVE` sets the bytes held back
before planning the expert pool. The default and minimum are 11.5 GiB for
the drafter, prefill scratch and transient allocations. Set a larger value
such as `STRIX_DS41_UMA_RESERVE=16GiB` for more headroom. The
direct path budgets registered host pages against Linux MemAvailable
and limits the extra capacity above the device-based plan to 8 GiB.
The recipe applies its own margin after this deduction. With transient
prefill, EP uses the live budget on each rank without the standalone
recipe's fixed pool cap. The two demand banks use the configured batch
row limit up to the maximum part size. Check the startup
`native experts` line for the final resident count. Increase the reserve
when other processes or larger serving workspaces need more headroom.

## Agent prefix policy (default)

Serve now resolves no cache flags to `--cache-profile agent`: 512 MiB host per rank, block 256,
8192 MiB post-allocation reserve on both nodes, in-run snapshots with reach 0, and session
snapshots only without DSpark. Disk and before-tail stay OFF. Native qualification (two Strix Halo nodes over 2x USB4 Gen3, PerfOpt kernel, production packs): prefix tool exactness on both ranks at 6000 and 8192 rows (max rows 4096 / 2048): miss, same-prompt, warm, in-run and byte-suffix resumes equal a fresh prefill (logits and state digest), 16 decoded tokens equal, 0 differences. Serve timing, a fresh process per arm, `--cache-profile off` vs the default in ABBA order over two turns (n = 4 pairs per size), generated text and token IDs identical in all 8 processes: cold 2K miss -0.14 s mean (pairs +0.09 / -0.46 / -0.13 / -0.08 s; not slower), an 8K prompt that shares its 2K prefix with the previous request -3.63 s (-24 %, 15.0 -> 11.2 s mean; every pair faster). Short prompts below one block do not hit.

Use `--cache-profile off` alone for the prefix baseline, or `--no-prefix-cache` to veto the bundle
and all explicit prefix features. Component OFF controls, legacy settings, explicit disk-zero
semantics, effective host/service-directory caps and pending work are listed in
[the DS cache contract](../../engine/serving/prefix-state-cache.md#deepseek-pair-agent-prefix-cache).
The launcher still selects DSpark automatically; implicit sessions never suppress it.
Inspection by `--print-effective-config` reports launcher settings; the executable's startup
`prefix policy` line and `/api/status` report the resolved cache policy after manifest fills.

## Additional qualified two-node code defaults (unset = on, `=0` = off)

Qualified on 2026-10-23 with three interleaved ABA rounds, every run bitwise against its reference, and the
full-workload gate; confirmed in a combined measurement.

| setting | default | qualification effect |
|---|---|---|
| `STRIX_DIST_CRC_PARALLEL`, `STRIX_DIST_HOST_CRC_OVERLAP` | on | hp: R6 -1.37 %, N8 -1.77 %, TTFT 2K/8K/32K -1.15/-1.24/-0.89 % |
| `STRIX_DIST_HOST_CHUNK_BYTES` | 4194304, the shared transport default (`=1048576`: the size hp was measured with; `=0`: one piece) | part of hp |
| `STRIX_DS41_ENGRAM_PAYLOAD_CACHE` | on (`_MIB` caps the budget) | TTFT -0.66/-1.17/-1.63 %, decode equal |
| `STRIX_DS41_ENGRAM_F16_PF` | on for prefill Engram pieces of 32..8192 rows except 49..64 (full aligned F16 view; `=0` off, read per call) | 48 x 64 tile with next-slab register prefetch, bit-identical to enqueue_f16_rows for finite F16 weights; isolated projection 0.86x at 512-4096 rows (1024: 88.1 -> 75.8 ms), 0.87x at 8192, 0.87x / 0.94x at 128 / 256, 0.54x at 32; with the exact fused multiply-add on, every piece uses 48 x 64 (1056 / 2048 rows up to -3.8 % vs 48 x 32); separate-only pieces <= 2048 rows use a 48 x 32 512-thread tile (1056 / 2048 rows 0.998x / 0.992x of 48 x 64; `STRIX_DS41_ENGRAM_PF_TILE=48` / `=48x32` force a tile) |
| `STRIX_DS41_ENGRAM_PF_FMA` | on for prefill Engram pieces on the 48 x 64 tile (every admitted row count; not under graph capture, on the per-thread default stream, or with `STRIX_DS41_ENGRAM_PF_TILE=24` / `=48x32`; `=0` off, read per call) | exact fused multiply-add for finite F16 weights x BF16 inputs that are zero or `2^-100 <= abs(x) < 2^101` (a per-call scan routes any other input to the separate form; bit-identical); isolated 8192-row projection 642.9 -> 613.6 ms (-4.5 %) |
| `STRIX_DS41_ENGRAM_TP` | on for every DeviceForward / BatchForward step of up to 8 rows (decode or prompt; `=0` off, `=r1` single-row steps only, the previous default) | the two ranks split the Engram projection's output rows (same per-row arithmetic) and exchange the halves: R1 -2.1 %, verify windows R2/R4/R6 -1.5/-1.0/-1.0 %, R8 -0.6 %, same tokens/logits/state; needs two ranks and the F8 engram_kv (`STRIX_DS41_F16_AS_F8`), else the full projection on each rank |
| `STRIX_DS41_ATTN_LEAN` | 3 (`=0` off, `=1` keeps the previous key dequantisation, `=2` the previous QK, softmax and PV) | packed-attention chunk kernels in fewer instructions, same values in the same order; serve TTFT 8,399 / 32,499 / 44,699 tokens -1.9 / -1.4 / -2.4 % (level 2) vs `=0`, logits and generated ids identical; level 3 vs 2: prefill window -7.0 % (32 heads) / -9.2 % (64 heads) per 8-row window, bytes equal |
| `STRIX_DS41_PREFILL_MOE_V2` | on (`=0` off; `STRIX_DS41_PREFILL_MOE_BAND`, default 4) | split IQ2_XXS gate/up and Q2_K down prefill kernels v2, same products and reduction tree; serve TTFT 8,399 / 32,499 / 44,699 tokens -5.9 / -6.9 / -8.0 % vs `=0`, logits and generated ids identical |
| `STRIX_DS41_PREFILL_MOE_V2_Q8` | on (`=0` keeps the v1 split kernels for Q8_0) | v2 split kernels for the Q8_0 shared expert and the Q8_0 x A8 16-row projections, same products and reduction tree; shared expert gate/up -20 / -20 / -32 %, down -26 / -33 / -40 % at 2048 / 4096 / 8192 rows, routed experts unchanged; every non-NaN result and NaN position identical |
| `STRIX_DS41_PREFILL_O_A8_FUSED` | on (`=0` keeps the separate quantization of o) | the attention combine writes o's A8 codes, deltas and sums (exact attention; also `ds41-attn-bf16flash-v1` layers, whose combine is the same code: same A8 bits as the separate pass, no timing receipt for that form yet); serve TTFT 8,399 / 32,499 tokens -1.3 / -1.2 % vs `=0` on the exact attention, logits and generated ids identical |
| `STRIX_DS41_PREFILL_ROUTER_V2` | on (`=0` keeps the v1 scores kernel) | prefill router scores on 32-row x 32-expert blocks with the next chunk loaded during the current one, the decode router's chains; router 20.71 -> 5.87 ms per 8192-row call; serve TTFT 8,399 / 32,499 tokens -1.9 / -1.5 % vs `=0`, logits and generated ids identical |
| `STRIX_DS41_DEFER_DECODER` | on (`=0` off) | a non-final server prefill piece skips its decoder cone (the next piece rebuilds what decoding needs; only the first decoder layer's compressed-KV / index entries of every row are kept); serve TTFT 32,499 / 44,699 tokens -3.3 / -5.9 % vs `=0`, logits and generated ids identical |
| `STRIX_DS41_ENGRAM_SPLIT_READ` | on (`=0` off) | a prefill piece reads its first Engram layer's rows first, so that layer no longer waits for the later Engram layers' rows; serve TTFT 8,399 / 32,499 / 44,699 tokens -5.6 / -3.4 / -1.4 % vs `=0`, logits and generated ids identical |
| `STRIX_DS41_ENGRAM_LOOKAHEAD` | on (`=0` off) | the server reads the next prefill piece's Engram rows into the payload cache while the current piece runs; serve TTFT 32,499 / 44,699 tokens -3.3 / -2.8 % vs `=0`, logits and generated ids identical |
| `STRIX_DIST_STAGED_READY_BYTES` | 262144 (`=0`: no readiness views) | needed by the two below |
| `STRIX_DS41_READY_LEAN`, `STRIX_DS41_MOE_READY` | on | Lean ready releases, MoE half sum through ready views |
| `STRIX_DS41_OB_READY_EPILOGUE`, `STRIX_DS41_READY_READS_ONLY` | follow `READY_LEAN` | without the lean form they are the slower previous epilogue |
| `STRIX_DS41_BATCH_PREFETCH` + `STRIX_DS41_PREFETCH_SIDE` | 24 MB, side stream on (`PREFETCH_ROW_MB` 3) | MALL read-ahead on a lowest-priority stream during the exchange waits; N2/N4/N8 -2.1/-4.9/-3.3 % on the Q8 sites |
| `STRIX_DS41_DECODE_PREFETCH` | 2 MB per row, o_b window | R6 -1.8 %, R1 0 on the Q8 sites |
| `STRIX_DS41_TRELLIS_OB_READY` | on | TP trellis o_b through the ready views (one copy+publish kernel into TX, add from RX; no SDMA D2H/H2D or events); with CRC_DEFER R1 -1.6 %, R6 -1.9 %, N8 -0.7 %, same bits |
| `STRIX_DIST_CRC_DEFER` | on | ready-view exchanges compute the TX CRC during the wire and the RX CRC after delivery, each checked through the next trailer (a step still fails on corruption; mixed modes fail at once) |
| `STRIX_DS41_IDX_DIRECT`, `STRIX_DS41_IDX_CAND_FILTER`, `STRIX_DS41_ATTN_SEG_HPW` | on | indexer skipped when the count is <= 512, candidate-only scoring for pool layers above 16K entries, shared heads-per-wave for N8 segments; short R1/R6/N8 -2.0/-2.7/-1.0 %, 128K -0.8/-1.9/-3.3 %, same bits |
| `STRIX_DS41_BATCH_SHARED` | `overlap` (`off`/`0`: before the routed experts; `split` unchanged) | BatchForward shared expert inside the half-sum exchange, N1/N2/N4/N8 -2.8/-3.2/-5.1/-5.2 % in qualification, same bits |

Exact decode launch and staging options (unset = on, `=0` = off each), in-process ABA on both ranks, every arm bitwise
(R1 tokens + logits slices, verify-window tokens, attention states; batch rows and states):

| setting | effect |
|---|---|
| `STRIX_DS41_TOUCH_BATCH` | a prefetch window's read-ahead touches in one launch (up to 16 spans) instead of one per span |
| `STRIX_DS41_TRELLIS_ROW_VIEWS` | multi-row steps pass strided rows straight to the dense-r1 trellis plan (no staging copy) |
| `STRIX_DS41_NORM_ILP` | norm_kernel gathers its loads before the first add / store |
| `STRIX_DS41_R1FUSE_ROUTES` | the router's top-k writes the expert routes (no separate build-routes launch) |
| `STRIX_DS41_COMPRESS_FAST` | compressor kernel in fewer instructions (same chains) |

All five together vs all off: R1 -0.95 % (26.94 -> 26.68 ms/token, 4/4 pairs faster), R6 -0.68 %, batch N8 decode -0.40 % / wall -1.16 %.
Alone vs off, R1: TOUCH_BATCH -0.31 %, TRELLIS_ROW_VIEWS -0.08 %, NORM_ILP -0.35 %, COMPRESS_FAST -0.34 % (R6 -0.59 %), R1FUSE_ROUTES -0.11 %; R6 not slower for any.

Attention-core qualification (in-process ABA x3 per cell, every arm bitwise on both
ranks: tokens, logits slices, attention states; prefill 32K / 400 rows logits + state digest equal):

| setting | default | effect |
|---|---|---|
| `STRIX_DS41_IDX_DIRECT` | on (`=0` off) | count <= 512: no indexer projections / scores / select. Short context R1 -2.0 %, R6 -2.7 %, N8 -1.0 % |
| `STRIX_DS41_IDX_CAND_FILTER` | on (`=0` off) | candidate users read and select only candidate blocks (> 16K entries). 128K R1 -0.8 %, R6 -1.9 % |
| `STRIX_DS41_ATTN_SEG_HPW` | on (`=0` off) | N8 segments share one heads-per-wave form (Hpw 4 instead of 1). With the above: N8 8K -1.1 %, 32K -1.4 %, 128K -3.3 % |

Still off (measured slower or neutral): `STRIX_DS41_PREFILL_SLABS` (8K +0.76 %), `STRIX_DS41_R1FUSE_QNORM_A8`, `STRIX_EXPERIMENTAL_MALL_Q2_DOWN_NT`.
With the trellis o_b site (below) the o_b product is the trellis plan, so the Q8 o_b ready epilogue does not run there;
the MoE half-sum ready path does.
The read-ahead skips trellis sites (their own pack) and runs only in the Q8 o_b exchange windows, so with the trellis
attention set it has little left to read in decode; it is kept on because it is exact and never slower.

## Exact schedule controls without a device receipt

These change launches only. Each keeps the bytes of the form it replaces, established by the host or device fixture
named in its row; none has a timing receipt yet, so no gain is stated and every row keeps a switch that selects the
previous form for a same-build comparison. A row that changes which launches overlap is off by default.

| setting | default | what changes | identity evidence |
|---|---|---|---|
| `STRIX_DS41_PREFILL_KV16_REUSE` | on (`=0`: every layer converts again; read per run) | with `ds41-attn-bf16flash-v1`, a sequence's BF16 mirror of the compressed KV entries is converted once per KV source layer (2, 8, 14, 20) and entry count, and reused by the layers that read that source, instead of once on each of the 38 layers with compressed keys. A run always starts from an invalid mirror, and the source's own step (its compressor, the peer's final entries) or an imported state invalidates it. The per-layer mirror of the window ring is not affected. | the mirror is a pure function of the source's entries; `strix-ds41-kv16-mirror-tests` replays the layer walk (fresh, odd lengths, extends, group members, import, an abandoned run, the cone) and compares every mirror word read with the per-layer form |
| `STRIX_DS41_ENGRAM_ROWS_FUSED` | on (`=0`: the decode launch, then the rounding launch; a cached lever) | prefill and decode steps prepare a piece's Engram rows (264-byte FP8 rows with E8M0 block scales to BF16-rounded FP32) in one launch of the shared row preparation's `decode_bf16` form instead of a decode launch followed by a rounding launch that read and wrote the same FP32 rows again. No norm is involved | the rounded value is the same FP32 product, rounded by the same function before the store instead of after a store and load; `strix-engram-row-prep-tests` compares the two forms and the model's CPU reference on all 65,536 (E4M3 code, E8M0 scale) pairs, NaN codes and zeros included; `strix-hip-ds41-formats-tests` holds the same comparison for the device kernels |
| `STRIX_DS41_INDEX_WMMA_WAVES10` | off (`=1` on) | Request a minimum of ten waves per EU from the compiler for BF16 index scores, grouped or per window. Does not enable BF16 scoring. | Experimental occupancy hint. Device identity and performance checks pending. |
| `STRIX_DS41_PREFILL_INDEX_SEGMENTS` | off (`=1` on; read per run) | the indexer of a prefill chunk's windows (query preparation, scores, selection, or the direct selection) runs in segment launches of up to four windows, the form the decode batch step uses, instead of one set of launches per window: 768 -> 192 launches for 2,048 rows with four lanes, eight-row scored windows and single-launch selection. A group's windows keep their lane scratches; the groups run in window order on the first lane's stream and the other lanes wait for them before their attention. This changes which launches overlap, so it is off until a device comparison. BF16 tensor scores (`STRIX_DS41_HIP_INDEX_BF16`) retain each window's WMMA split and row groups | the views and kernel bodies are those of the per-window calls; `strix-ds41-index-segments-tests` replays both schedules over the lane scratches (lanes 1 to 16, every mix of empty, direct and scored windows) with a negative control |
| `STRIX_DS41_SHARED_OVERLAP` | off (`=1` on; read at load) | BatchForward decode runs each layer's shared expert on its own HIP stream: forked from the main stream by an event after the A8 of the FFN input, it runs alongside the router and the routed experts (K2 trellis, rot-lut or IQ2/Q2_K banks) and is joined back by an event after the routed experts, before the combine or any other step reads its output. The fork and join are recorded inside the batch graph capture (`STRIX_DS41_BATCH_GRAPHS`, `STRIX_DS41_BATCH_GRAPH_SPANS`). A trellis shared expert gets its own stream workspace on the trellis context (opt-in memory outside `footprint()`, printed at load). Admitted with the replicated shared expert before the routed experts (`shared_mode` 0, no shexp-tp): world 1, and world 2 only with `STRIX_DS41_BATCH_SHARED=off`; any other configuration prints `ds41 shared overlap: declined` and runs the incumbent order. This changes which launches overlap, so it is off until a device comparison | every kernel keeps its views, inputs and arithmetic; the shared expert reads only the FFN input and its A8 and writes only its own scratch and output, none of which the router or the routed experts read or write; the same-build check compares token ids and logits with `=0` |
| `STRIX_DS41_IDX_SCAN_TILE` | off (`=1` on; a cached lever) | the scalar index scores of a call whose compressed key set takes more than half of the device's L2 (`hipDeviceAttributeL2CacheSize`, read at run time; long contexts) run in a cache-aware tile (the shared [index scan planner](../../../include/strix/attn/index_scan_plan.hpp) and [tiled scan kernel](../../../src/attn_core/index_scan_tiled.hpp), DS41 binding `Ds41IndexScan`): row groups of 16 or 32 queries instead of 8 (fewer passes over the keys) and then two keys per thread (fewer passes over the prepared queries), only while the grid keeps at least two blocks per compute unit; a block stops at its row group's largest causal count. Calls whose keys fit the cache (short and medium prompts, ratio-128 layers) keep today's launch. Prediction for a 128-row window over 32,768 keys (131,072 positions, ratio 4): key reads 35.7 -> 8.9 MB per call (row groups of 32; the prepared-query reads, 77.6 MB of L2-resident rows, are unchanged). The segment launcher and the BF16 tensor scores are unchanged | each score is the incumbent expression on the same (row, key) operands with `-ffp-contract=off`, stored under the same condition, and unstored positions stay unwritten: the same score bits, hence the same selected IDs, ties and candidate masks; the incumbent scores kernels' machine code is unchanged and each tile's per-key FP/dot instruction mix equals theirs (gfx1151, `ScratchSize` 0); the planner's admission, traffic model and scan bound are covered by `strix-index-scan-plan-tests`. Device identity and timing at 16K/32K/64K/128K are pending |

Decode steps (DeviceForward and BatchForward) write an A8 operand (int8 codes, deltas and sums per 32 values) only
for a site that reads it. A site the process runs from the trellis pack reads the FP32 rows, so with such a site the
attention-site RMSNorm (when `attn_q_a` and `attn_kv` are both on the pack), the attention combine (`attn_output_a` on
the pack), the `attn_output_a` product epilogue (`attn_output_b` on the pack) and the final norm (trellis head) leave
the A8 out; a Q8 `attn_output_b` quantizes its input itself only on a layer whose `attn_output_a` is on the pack. The
FP32 outputs and every A8 a site reads are unchanged; there is no switch. `strix-ds41-a8-readers-tests` walks every
route combination against the previous rule (the table is `include/strix/ds41_a8_readers.hpp`).

## Current two-node defaults (2026-10-26)

The qualified two-node revision `481aeb0f` keeps these additional defaults. Each was gated on the nodes;
this publication merge does not establish a new device qualification.

| setting | default | override or constraint |
|---|---|---|
| `STRIX_DS41_DENSE_SELECT` | on: exact per-site dense prefill selector | `=0` restores the configured dense forms |
| `STRIX_DS41_ATTN_WINDOW_FOLD`, `STRIX_DS41_ATTN_LIVE_CHUNKS`, `STRIX_DS41_ATTN_TILE_F16` | on: exact attention window folding, live chunk scheduling and half-precision tiles | `=0` disables each independently |
| `STRIX_DS41_ATTN_LDS_SWIZZLE` | on: the f32 attention tiles (4 heads per wave, f16 fallback tiles) permute their 16-byte LDS vectors; the tile choice is unchanged | `=0` off; rank ABA R6 n=5 exact (tokens, logits slice, window tokens, attention state, both ranks) -0.20 % (3/4 faster), R1 neutral; batch ABA N8 n=5 exact, decode median -0.04 % |
| `STRIX_DS41_MOE_PREFILL` | split MoE prefill form 7 | `=0` disables it |
| `STRIX_DS41_SERVE_WARM` | warm the serving paths before READY | `=0` disables it; the default logs and skips decode warm-up if the KV pool cannot hold the dummy slots; explicit `=1` still fails when they do not fit; split decode skips it |
| `STRIX_DS41_DSPARK_CALIB` | on with the warm-up setting outside split decode | explicit `=0` / `=1` overrides it |
| `STRIX_SERVE_OBSERVE_EXPIRY_S` | 60 seconds after an arming request | `=0` keeps observation armed until process exit; `/metrics` and `/api/status?detail=1` renew it |

Approximate BF16 attention and FP16 dense prefill remain opt-in. Their projection, layer range, row threshold,
A8, fast and split-workspace controls are part of the prefix-cache namespace, so incompatible states do not share
cache entries. The optional FP16 dense route uses hipBLASLt when its library and headers were found at configure time.

## Default invocation = the measured production command (2026-10-26)

The rank, batch, prefill and serve apps resolve their production environment and flags themselves
(`include/strix/deepseek41_pair_defaults.hpp`), so the plain command

```
strix-deepseek41-serve MODEL.gguf --rank R --transport usb4auto      # rank / batch the same; prefill: --transport usb4-auto
```

runs what the 2026-10-26 qualification measured, when the binaries were built with the trellis library:

```
cmake ... -DSTRIX_DS41_TRELLIS_LIBRARY=<trellis archive> \
  -DSTRIX_DS41_TRELLIS_INCLUDE_DIR=<dir with strix_trellis.h>    # STRIX_DS41_TRELLIS_API defaults to dense_r1
```

Without the library the build still works; the trellis packs are then skipped with one notice. Measured (TTFT 1K 2.098 -> 1.954 s, 8K 11.090 -> 9.757 s; R1 -1.9 %, R6 -2.4 %, N8 -2.2 %;
serve C1 43.58 -> 48.00 tok/s; every run exact):

| item | default | off |
|---|---|---|
| production identity: `STRIX_DS41_OVERLAY=<packs>/c-u6.gguf STRIX_DS41_CB4=1` | on when the pack is found | `STRIX_DS41_OVERLAY=0` |
| trellis mix-B at every dense site: `STRIX_DS41_TRELLIS=<packs>/ours-K4 STRIX_DS41_TRELLIS_MIX=head=<packs>/ours-K5 STRIX_DS41_TRELLIS_SITES=all STRIX_DS41_TRELLIS_DENSE_FULL=1 STRIX_DS41_TRELLIS_HEADOUT=1` (not the EP prefill app) | on when both packs are found and the build links the dense_r1 trellis library | `STRIX_DS41_TRELLIS=0` |
| rank / batch `--tp-attention --engram-direct` | on (TP attention with two ranks) | `--no-tp-attention`, `--engram-mapped` |
| prefill `STRIX_DS41_EXPERT_TP=0` (EP prefill) | on | an explicit value |
| serve `--peer-timeout 120 --prefill-path device --slots 8 --prefill-rows auto` (largest piece of 16384 / 8192 / 4096 rows both ranks admit after the weights and the drafter load (32768-row pieces measured slower than 16384: 8.01 / 28.30 / 39.94 vs 7.94 / 27.44 / 38.98 s at 8,399 / 32,499 / 44,699 tokens, same logits and tokens); FAST / TURBO: a 32,768-row capacity first when it fits, so an in-band text prompt or its aligned prefix continuation can run as one D1 piece (default pieces stay 16384), else 2048 when it fits; when no piece fits both ranks refuse before READY with the numbers (pass `--prefill-rows N` to override); Pair, context 49152, fresh prompts: 8,399 tokens 14.57 -> 10.34 s, 32,499 tokens 60.8 -> 39.1 s (16384 vs 2048 rows), same logits and tokens) | on | the explicit flag (`--prefill-rows N`) |
| serve `--dspark <model dir>/*-DSpark-MXFP4.gguf --dspark-vocab auto:<packs>/vocab` | on when the draft is found (auto-off for `--native-experts --slots 1` unless `--dspark`, `--hybrid-proposer` or `--dspark-window` is passed, since drafter memory evicts disk-tiered experts); the restricted vocabulary also requires `core48k.bin` and `core32k.bin`; explicit prefix session snapshots use the plain target | `--no-dspark`, `--dspark-vocab full` |

`<packs>` is `STRIX_DS41_PACKS` when set, else `<model dir>/packs`, else the model's directory (`STRIX_DS41_PACKS=0`:
no packs). An argument on the command line wins over the default, a variable already in the environment is never changed,
and a missing precondition drops its item with one `deepseek41 defaults:` line on stderr. `--print-effective-config`
prints the resolved environment, arguments and these seven session lines before any device work:

```text
session cache off
session ram_bytes RAM_BYTES
session max_parked MAX_PARKED
session disk off
session disk_bytes DISK_BYTES
session directory CACHE_DIRECTORY
session reason OFF_REASON
```

All four apps print these session lines, including under `STRIX_DS41_BASELINE=1`.
The default text server uses the shared cohort scheduler. It can group eligible
prompts in one device prefill pass and verify up to 16 target rows in one
forward. Each request still has an eight-row window limit. When the discovered
DSpark asset is present, the scheduler budgets its proposals against those
same target rows. Use `--no-dspark` to compare plain decode at the same width.
With a drafter on both ranks, native cooperative drafting splits the draft
head. Cohort lane speculation also splits routed experts when cooperation is
enabled (the default). With `--serve-route cohort --slots 8 --dspark-ranks 2`
and a DSpark asset, each rank keeps eight contexts and their kept-row staging.
Rank 0 loads routed experts 0–63 and rank 1 loads 64–127. Each evaluates half
the draft head. The live drafting limit still applies to each round.

Check for `cohort DSpark EP2` and `effective 1` on both ranks. The pair hello
and worker identity include the effective setting. Inspect
`cohort_speculation.cooperative` in `/v1/capabilities`, `dspark_cooperative`
in `--print-effective-config` and `dspark_contexts` in each memory row.
These fields describe admission. Two-rank device identity remains to be verified.

Set `STRIX_DS41_DSPARK_COOP=0` on both ranks for owner-local cohort drafting.
Each drafting rank then loads all routed experts and keeps contexts only for
its slots (four each at eight slots with two drafters). With one drafter,
rank 0 owns all slots. A rank with no owned slots loads no drafter.
Both modes borrow the target embedding only when it provides the base tensor.
A replacement embedding requires a separate base copy for DSpark.

Sampled rows of the cohort route are decided one collective call per row by
default. `STRIX_DS41_COHORT_SAMPLE_BATCH=1` on both ranks batches a round's
sampled rows and each sampled window into one gather, one sampler call and one
publish ([details](../../engine/scheduling/multi-request-cohort.md)); it stays
opt-in until its device check is recorded.
For C=16 trials restart both ranks with matching settings. Check the
`ds41 TP down` line for a nonzero cap. The cap applies before tiling to the
physical launch row bound, which can be smaller than the logical slot count.
For sampled traffic check `cohort_sample_batch` in the effective configuration
and the `cohort sampled rows` startup line. The rank handshake checks agreement.
Native decode and greedy selection do not use batched sampling.
The shared text route accepts up to 64 logical slots. When there are more slots
than physical rows, the scheduler rotates through the ready lanes in bounded
passes. The batch CLI uses the same physical limit when splitting a wide cohort.
In that regime the position pool defaults to physical rows times context.
The server reserves space for each prompt and generation budget. A request
waits when its reservation fits the pool but no current free range can hold it.
Use `--pool-positions 0` on the server or `--pool 0` on the batch CLI for dedicated
slot storage. The server reports the resolved pool and row counts in
`/v1/capabilities`.

The native route is available through `--serve-route native` and is selected
automatically for explicit native-only startup features such as vision or frame
imports. An explicit pool without a route selection keeps the native route at
the incumbent slot widths. Use the native route for HTTP state imports.

Serve also reports `session cache: off (OFF_REASON)` on stderr when sessions are
not admitted, including a plain invocation. With the current empty qualification
table, the reason is `route not yet GPU-qualified: tp2-http-target` or
`route not yet GPU-qualified: tp2-http-batch-dspark`, according to the resolved
producer. Inspection includes the same message as a `notice session cache: off
(OFF_REASON)` line. Under the DeepSeek baseline the reason is `baseline switch`;
an explicit cache off switch reports `off switch`.

Master switch `STRIX_DS41_BASELINE=1`: nothing above is added, and the code defaults adopted on 2026-10-25/26 are set
to `=0` (`STRIX_DS41_SHARED_GROUPED`, `SHARED_DOWN_FUSED`, `MOE_PREFILL`, `DENSE_SELECT`, `ATTN_WINDOW_FOLD`,
`ATTN_LIVE_CHUNKS`, `ATTN_TILE_F16`, `SERVE_WARM`, `DSPARK_CALIB`) unless set explicitly: the plain command as it ran
before, without those items. The CPU test `strix-deepseek41-pair-defaults-tests` checks the resolved command against the receipt
and every off switch.

## External prefill import

The pair serves native prefill by default. For an explicit external import, both ranks reserve and verify the state
before either makes its slot available to decoding. If either rank refuses the transaction, both discard the provisional
slot. An HTTP import refusal that permits a local retry reports `imported: false` and `fallback: "pair"`. Retry the prompt
with the pair's normal completions endpoint.

`STRIX_HANDOFF_PAIR_COMMIT=0` on the lead restores the previous import exchange for comparison. Restart the pair for
this switch. `--import-timeout-ms` bounds the wait from enqueue to the commit vote (default 300000). The producer's
arithmetic identity is separate from the import protocol and requires its own qualification.

With `--vision`, omitted `--prefill-rows` resolves to an explicit 512 rows and prints a startup notice.
An explicit numeric value is preserved; explicit `--prefill-rows auto` with vision is still refused.

## Product profiles

Use the same `--profile exact|fast|turbo` on both ranks. `exact` (also `default`)
keeps the production arithmetic above. `strix-deepseek41-serve` with no `--profile`
resolves FAST and says so at startup; `--profile exact`, `--baseline` or `STRIX_DS41_BASELINE=1`
keeps the exact tier, and the rank, batch and prefill tools stay exact without a word.
FAST (the implicit model preset) selects the D1
prefill composition, per request, for prompts of 4,096-8,192 and 8,193-32,768 tokens on
the gfx1151 pair with one lane, and, on top of an admitted D1 request of 8,128-8,192
tokens, the bounded decoder replay R=512. Held-out gate v2 passed for D1 in the 8K and
32K classes and for D1 + R512 in the 8K class (R=256 failed FAST and stays explicit
only; the 32K replay row waits for its gate); the timing receipts are pair prefill CLI runs at 8,128 / 8,192 and 32,768 tokens
(details in [optimizations.md](../../optimizations.md#ds41-fast-d1-band)). The pair
prefill CLI and the HTTP server resolve the same band on the full prompt length.
In FAST and TURBO a single text run can take D1 with in-run checkpoints or
a D1 prefix hit. The full prompt must fit the admitted capacity. The default
idle tick can run the entire suffix even when it is shorter than the band.
Both ranks agree on the resume position and checkpoint plan before dispatch.
A declined D1 vote restarts a resumed request from position zero and reports
zero reused rows.

The cohort server keeps the D1 marker with each in-memory slot checkpoint.
After restoring that slot, it steps up to the next attention window before
offering the remaining rows to D1. Slot resets clear the marker.

The prefix cache uses a separate D1 chain in RAM and a versioned disk namespace
(`ds41-d1-prefix-v1`). Checkpoints fall on complete cache blocks and attention
windows. A hit restores the ring, compressed keys, index, carries and token
history. Flash attention rebuilds its BF16 mirrors from the canonical state.
An extension with different compressed KV or index bytes for a shared block
cannot replace or extend that chain. The server keeps decoded session snapshots,
bounded replay and opt-in W4A4 results out of the D1 prefix chain. Resumes and
retained interior checkpoints run without the bounded decoder replay.
Image rows, group passes, bounded scheduling units, explicit piece cuts,
a session directory and native prefix hits keep their previous paths.

Optional agent checkpoints still defer after paired admission when there is
neither an observed shared prefix nor a stable prefix of at least one block.
`STRIX_SERVE_DEFER_UNSHARED_PREFILL_SNAPSHOTS=0` on both ranks retains those
checkpoints for ordinary D1. Explicit capture settings also retain them.
`--profile exact` selects native arithmetic. The D1 cache path needs separate
two-rank checks of logits, state, generated tokens and timing. A suffix can
select different dense kernels by row count, so the existing CLI measurements
do not establish cold versus warm bit equality or served throughput.

The bitwise schedules `STRIX_DS41_ATTN_A8` (attention A8 hand-off in decode) and
`STRIX_DS41_PREFILL_JOINT_LAYER` (joint routed-MoE pass of layers with at most 1,024 rows) are
on by default with `=0` and the baseline as off switches; their pair identity run is pending.
TURBO inherits admitted FAST. IU4 has no TURBO cell (measured slower). Explicit arithmetic switches still opt
into experiments. Startup inspection reports D1 and R=512 pending because the prompt is
unknown.

DSpark is automatic in every tier for the eligible HIP pair route with its draft asset, except
`--native-experts --slots 1` where it defaults off so drafter memory does not evict disk-tiered
experts (pass `--dspark` to force).
Use the [DSpark guide](dspark-drafter.md) for discovery and overrides. The HTTP pair enables
[grouped prompt prefill](../../engine/serving/serving.md#grouped-prompt-prefill) where its
own group route admits it.

On the CUDA replica, EXACT, FAST and TURBO keep the native decode defaults including
lean state, Q8 R1, fused decode, automatic eviction, controller and draft policies,
graph warm-up and the file-backed residency policy. The CUDA prefill service enables
host promotion. CUDA TURBO projects onto FAST. Pending CUDA prefill rows retain their
reference fallback. See [CUDA standalone](rtx-standalone.md) for deployment controls.

## Transport and USB4 layout (P17.4)

The pair server defaults to `--transport usb4auto` (manifest `usb4_host_auto`).
To request size-routed GPU-direct exchange, use `--transport usb4gpu`
(`usb4-gpu` in the prefill CLI, `usb4_gpu_auto` in the serve manifest).
The opener is shared with GLM, MiniMax and Qwen pair prefill.
See the [transport routing guide](../../coord/transport-routing.md).

- With host and GPU-direct streams, the default table routes up to 64 KiB over
  host and up to 1 MiB over two direct rings. For larger exchanges, it uses host
  up to the configured host capacity and mixes host and direct only beyond that
  capacity. When the initial host capacity is between 64 KiB and 1 MiB, the table
  uses the mixed path above 1 MiB until the host path grows.
- With no GPU-direct streams, the requested direct mode falls back to host and
  reports `gpu-direct unavailable ... host path only`.
- Both ranks quiesce posted direct receives when serving goes idle. D1 admission
  still checks the negotiated transport and the measured prefill composition
  for each request.
- Historical P17.4 comparison of 2bq vs layout 1 on the same binary and kernel:
  R6 window +2.9 %, prefill 8K +1.6 %, serve 8K TTFT -10 %, serve C2..C8
  +4..7 %, R1 -1 % (two host streams instead of four), batch tied.
  The same comparison found 2b at latency_qos_us 0 slower across these cells.
- `STRIX_DS41_DECODE_WIRE=fp32` (also `f32`) is the default on every profile. Both ranks may opt into
  `bf16` under FAST or TURBO, or `i8b64` under TURBO only. Both packed formats change bits and require
  `STRIX_DS41_DECODE_XPORT=channel`, baseline off and `STRIX_DS41_OB_SPLIT=1`. They use one frame per join.
  For 80 full-width joins of 5120 values, the predicted payload per row per direction is 1,638,400 bytes
  in FP32, 819,200 in BF16 or 435,200 in i8b64 (64 codes and one FP32 scale per block), excluding framing.
  INT8 decode awaits device quality and throughput checks. `STRIX_DS41_WIRE_INT8` controls prefill separately.
- `STRIX_DS41_OB_SPLIT=K` (o_b exchange in K column chunks overlapping the products) is exact but slower on the host path (R6 +1.2 / +3 / +5 ms at K=2 / 4 / 8). It stays opt-in.
- `STRIX_DS41_HALF_SUM_CHUNKS=K` (1 to 4, default 1) splits the batch decode MoE half sum on the decode Channel
  (`STRIX_DS41_DECODE_XPORT` channel route) into K row chunks. Each chunk is summed into its own TX slot and posted
  before the next is summed. The shared expert or read-ahead overlaps every chunk on the wire, and each chunk's combine
  waits only for its own RX slot. A row's half sum reads only its own routes, and the combine is elementwise, so the
  sums and their order are unchanged (EXACT). Both ranks agree on K at load; a mismatch keeps one message and the
  startup line `ds41 decode half-sum chunks` reports requested and effective values. Other exchange routes keep one
  message. Check `ds41 decode xport` for the effective Channel and f32 wire.
Packed wire ignores K. For a 16-row launch try K=2 then K=4 separately.
Each launch uses at most one chunk per active row. The predicted C8/C16 gain is not measured yet, so the lever stays opt-in until an interleaved pair A/B with
  identical ids and logits gives a receipt.
- `STRIX_DS41_HALF_SUM_DUAL=1` (experimental, default off) launches both routed halves together for local
  single-row BatchForward with a replicated shared expert and no pipeline split. Both outputs retain their
  separate positions in the delayed sum. Set to `0` for separate launches. gfx1151 qualification is pending.
- `STRIX_DS41_HALF_SUM_ADD=1` (default off) fuses the shared expert's partial (shexp-tp, shared split) into the MoE
  half sum: one launch writes `half sum + partial` into the exchange row instead of the half sum followed by an
  in-place add over the coherent TX rows (one launch and one read-modify-write of `R x H` floats per chunk or
  message). It is the same single fp32 addition of the same two values, so the bits are unchanged (EXACT); the
  incumbent half-sum kernel is untouched. It stays opt-in until a same-build pair comparison with identical ids and
  logits on both ranks gives a receipt.

### One node: `--transport single` (world 1, unqualified)

`strix-deepseek41-serve MODEL.gguf --transport single` serves the whole model in one process (rank 0, world 1, no
communicator; manifest transport kind `single`, `world = 1`). Every expert and both vocabulary halves are resident on
the node, agreement exchanges agree with this rank's own message, and the device prefill runs without the row split
(its admission budgets 352 KiB per prefill row instead of the pair's 272 KiB). Pair-only routes are refused by name:
the cohort route (use `--serve-route native`), `--pair-mode`, `--hetero-listen` and tensor-parallel attention. DSpark
drafts on the only rank. A deployment manifest resolves topology `single` from this node's measured facts
(`nodes = 1`). The pair's defaults and arithmetic are unchanged; the one-node route has no device receipt yet, so it
carries no performance or exactness claim. `strix-ds41-prepare-load MODEL OUT single ep` prepares its expert-parallel
artifacts.

## Production identity (environment of both ranks)

```
STRIX_DS41_OVERLAY=<requant>/ov/c-u6.gguf STRIX_DS41_CB4=1
STRIX_DS41_TRELLIS=<packs>/ours-K4 STRIX_DS41_TRELLIS_MIX=head=<packs>/ours-K5
STRIX_DS41_TRELLIS_SITES=all STRIX_DS41_TRELLIS_DENSE_FULL=1 STRIX_DS41_TRELLIS_HEADOUT=1
```

Attention sites on trellis in the qualified two-node configuration: every mix-B dense class incl. q_a / kv / q_b / o_a / o_b
reads its K4 pack. Needs the build `STRIX_DS41_TRELLIS_API=dense_r1` (the CMake default) linked against a trellis library with the dense-r1 and grouped GEMV APIs
(grouped wo_a GEMV, dense-r1 q_a + kv pair, cold schedules). `STRIX_DS41_TRELLIS_OA_GROUP` (grouped o_a) and
`STRIX_DS41_TRELLIS_QAKV_PAIR` (q_a + kv in one launch) are on by default and bit-identical to their off forms (=0).
Measured (pair, ABA, same binary, only the env differs): R1 34.7 -> 31.15 ms/token (-10.2 %), R6 window 63.17 -> 60.59 ms
(-4.1 %), N8 85.38 -> 83.56 ms/step (-2.1 %), every run exact against its reference. The previous production set
`STRIX_DS41_TRELLIS_SITES=shexp,head` keeps its bits on this build. Quality: mix-B with all dense classes on
K4 is the configuration of the trellis quality report (full set KL 0.0446, paired vs c-u6 -0.0001).

The earlier trellis mix-B (shexp + head sites, K4 dense / K5 head) passed its quality gate
(full-set KL equal to the 6.5-bit format). Either trellis library (CMake `STRIX_DS41_TRELLIS_API` v12 or splitk04)
gives the same bits. Serve: `--prefill-path device --dspark <DSpark.gguf> --dspark-vocab auto:<vocab>`.

## HTTP service boundaries

The default text cohort route supports repetition, presence and frequency
penalties and `logit_bias` for greedy and seeded requests through the
[shared transform selection](../../engine/serving/serving.md#logprobs-and-logit-transforms).
The native compatibility route rejects active transforms. Neutral fields keep
the ordinary selection path. Check `/v1/capabilities` for support on the selected route.

Device prefill reports `prefill_admission` with the requested rows, admitted
capacity and normal piece width. Automatic sizing reports both votes in
`rank_rows` and both host memory readings in `rank_mem_available_gib`, in rank
order. Missing readings are `null`. A capacity decline identifies the limiting
rank. A wide whole-prompt buffer can still serve smaller pieces beside
decoding requests.

Both routes publish the resolved tier and a worker identity that includes
the target and drafter digests.
Pooled workers report free KV bytes from the allocator and the pool's layout.
Dedicated slots publish unknown KV credit. Point a router at the leader of a
sharded pair. The [ownership hooks](../../engine/serving/adaptive-cluster.md#ownership-and-observation)
require a separate complete worker on each rank and remain inactive on this launch.

Device serving now defaults to a 250 ms soft service target and stable short-first
admission/waiting-prefill selection. These additions still require both-rank GPU and
mixed-load qualification; the P17.1 figures above do not qualify them. See the
[server contract and legacy-budget precedence](../../engine/serving/serving.md#deepseek-v41-pair-scheduler).
While no request decodes and no other prompt waits for its prefill, the pending prefill runs the rest of its
piece at once instead of 250 ms units (same bits; a request that arrives meanwhile waits for that piece);
`STRIX_DS41_SERVE_IDLE_WHOLE=0` keeps the bounded units while idle.
From five live requests the serve prefills waiting prompts before the next decode step (admit-first, same tokens);
`STRIX_SERVE_ADMIT_FIRST=0` keeps decode first.
Use `STRIX_DS41_SERVE_SERVICE_MS=0` for coarse row budgeting and
`STRIX_DS41_SERVE_SHORT_FIRST=0` for FIFO; restart both ranks when changing settings.

Conversation checkpoint/park/resume is a production [session-cache feature](session-cache.md).
Automatic admission requires a GPU-qualified route; the qualification table is
currently empty. Explicit rank commands run the qualification gate. Sessions
honour only `STRIX_DS41_BASELINE`; generic baseline settings retain their existing
DeepSeek behavior.
