# Hy4-flash

[Español](README.es.md)

**Experimental HIP support** on Strix Halo (`gfx1151`). `strix-hy4-rank` runs on one node
or on two nodes with a layer split or TP2. In builds with `STRIX_FAMILY_HY4=ON`, the shared
HTTP service connects all three placements. The [serving routes](#serving-routes) list the
launch requirements and the scope of device evidence. The manifest, native rank and
HTTP service resolve FAST when the profile is omitted.

## Pack

Q4_K_M GGUF in two parts, read together (pass both paths, in order):

| file | bytes |
|---|---|
| `Hy4-flash-Q4_K_M-00001-of-00002.gguf` | 104,986,517,504 |
| `Hy4-flash-Q4_K_M-00002-of-00002.gguf` | 63,360,616,128 |

Tensor bytes 156.78 GiB (1416 tensors). The Engram table stays on disk and is read row by row. The rest is resident:
about 91 GiB on one node, or about 45 GiB per node in the layer split.

## How the forward pass is bound

Support is a binding on shared code (AGENTS.md, "Adding a model"). The table maps every stage to the shared
component that runs it on HIP, and says what is specific to this model.

| stage | shared component | model-specific code |
|---|---|---|
| tokenizer, chat template, tool-call parser | `serve/bpe_tokenizer` (split rule `hy_v4`), `serve/hy4_chat` on `serve/chat_template_kit` | template dialect (special-token suffix, reasoning efforts) |
| weights, tensor names | GGUF reader + `weight/tensor_map` table, `core::HipRangeWeightLoader` per part and layer range | the naming map (`weight/adapters/hy4`), which tensors a layer range needs |
| embedding (Q8_0, four streams) | `launch_hip_embedding_rows` + `ops/glu` epilogue | none |
| Engram rows (layers 1, 11, 21, 31) | `engram::RowReader` (host pages) → `engram/hip` row prep + inject kernels | the hash spec (`src/hy4/hy4_engram_spec.cpp`), the gate/scale buffer layout |
| hyper-connection mixes, collapse, expand | `core/hc_core` (`include/strix/hc` contract) + fused mix/collapse/RMSNorm `core/hc_collapse_rms.hpp` (`STRIX_HY4_FUSED_HC=1`) | none (Hy4 spec preset in the contract) |
| RMSNorm (7 per layer) | `ops/norm` kernel, `OutputForm::bf16_double` | norm traits (declared square root, FP32 weights) |
| dense projections (q_a, q_b, kv_a, out, gate, dense FFN, shared expert, latent down/up) | decode: `q8_rows` direct form (+ BF16 store epilogue); prefill: `core/f16_dense_tall` q8a8 rows GEMM; router: dense rows tile | none |
| RoPE (interleaved tail, theta per layer kind) | `ops/rope` launcher + native table | theta per layer kind |
| latent cache row [512 \| 64] | `attn_core/cache_rows` writer | per-layer cache plan (`hy4_hip_plan.hpp`) |
| absorbed MLA heads (K_b, V_b) | `q8_rows` grouped heads (one launch, decode); q8a8 rows (prefill) | none |
| group indexer (compressed pool, score, select) | `attn_core/group_pool`, `group_score_scan`, `group_select_kernel` (`include/strix/attn/group_indexer.hpp`) | the Hy4 indexer preset |
| sparse MLA with sinks (DSA list / SWA ring 512) | `attn_core::sparse::launch_flash_rows` with the `mla_contract` policies | DSA / SWA specs (contract presets) |
| output gate | `ops/glu` sigmoid gate | none |
| router (F32, top-16, scale) | dense rows (F32) + `moe_core` route wave kernel, `moe/route_policy` preset `hy4` | none |
| routed experts (gate/up Q4_K, down Q4_K/Q6_K, clamp) | decode: A8 probe + down kernels; prefill: grouped FP16 known-rows core | none |
| expert combine + shared add | `moe_core` combine + `ops/glu` epilogue | none |
| head (BF16, 120832 × 3072) and next token | `hip_lm_head_launcher`; device greedy row (`hip_generation_output`) | none |
| two-node split | `pair::layers` layer pipeline (exact BF16 seam by default via `STRIX_HY4_SEAM_BF16=1`, `24,576 B/row`; `=0` restores FP32 `49,152 B/row`), `pair/link` transports | default cut = middle layer |
| tier word | shared resolver (`strix/engine_profile.hpp`) | the lever rows (`include/strix/profiles/hy4.hpp`) |

### Files under the model directory and why they cannot be shared

| file | what | why it is model-only |
|---|---|---|
| `src/hy4/hip/hy4_hip_forward.{hpp,hip}` | the stage order of the forward pass on the shared entries above | the composition of this model's forward (stage order, tensor names, traits); it defines no kernel, every device kernel is a shared template |
| `src/hy4/hip/hy4_hip_plan.hpp` | stage table, per-layer cache plan, prompt window rules, pair cut | Hy4 geometry and layer kinds (indexed / sliding / Engram) as data |
| `src/hy4/ref/hy4_host_ref.{hpp,cpp}` | the CPU oracle | the model's declared arithmetic, stage by stage; it calls the shared host references where they compute the same bits |
| `src/hy4/hy4_engram_spec.cpp` | Engram hash spec | the model's hash constants and table geometry |
| `src/hy4/serve/session_service.{hpp,cpp}` | family options, effective configuration, pack admission | the family adapter of the shared serve factory (the same shape as the other families) |
| `apps/hy4_rank_main.cpp`, `apps/hy4_ref_main.cpp` | the device runner and the oracle runner | command lines of this model |
| `include/strix/profiles/hy4.hpp` | lever rows of the tier word | data for the shared resolver |
| `models/hy4-flash.toml` | descriptive entry | settings |

## Arithmetic class

The device reference is **BASE**. In scalar decode and verification, the stock Q8_0 projections and absorbed
heads read FP32 activations. Routed decode experts use A8. Batched prompt projections use their own arithmetic,
including Q8_0 weights with A8 inputs. The optional FAST Q8_0 output head reads FP32 inputs on the last prompt
row, scalar steps, verification rows and drafter calls that share the output projection. The CPU oracle check
compares teacher-forced and greedy token IDs. Device reductions can differ from the host reference at the bit level.
The layer split reproduces the one-node IDs and last-position logits digest. The
prompt window width changes no bit either (1024- and 2048-row windows give the same digest), but a batched prompt is
not bit-equal to the position-by-position prompt: in one measured case the greedy ids part after 68 generated tokens.

The host reference (`src/hy4/ref/hy4_host_ref.hpp`, contract `hy4-host-ref-v1`) runs one decode step at a time over
the text model: weights decoded to their exact stored values and widened to FP32; activations rounded to BF16 where
the reference model rounds (Linear outputs, norm outputs, the four residual streams); FP32 for the router,
hyper-connection mixes, indexer pooling and scores, softmax and the head; the shared declared reduction order and
transcendental functions, no fused multiply-add, lower index on ties. `Config::tiny()` with `synthetic_weights()` runs
the whole structure on random weights.

Tokenizer: begin of sequence 120000, end 120025 (the stop token), padding 120002; added tokens 120000..120831 are
matched whole; the post-processor adds no token (the chat template writes them). The pack may carry its own copy of the
chat template; `hy4_chat_dialect()` reads its special-token suffix and reasoning efforts and refuses a template without
them.

## How to run

Build with `-DSTRIX_ENABLE_HIP_RUNTIME=ON -DSTRIX_FAMILY_HY4=ON -DSTRIX_BUILD_EXPERIMENTAL_Q4K_A8_PROBE=ON`.

One node:

```
strix-hy4-rank PART1.gguf PART2.gguf --ids-file prompt.ids --gen 128 --context 4160 --top 0 [--prompt-rows 2048] [--profile fast|turbo]
```

`--profile turbo` (`hy4-turbo-v1`) runs the fast cells until a higher cell has a measured regime.

`--ids-file` holds token ids (comma or space separated). `--prompt-rows R` runs the prompt in batched windows of R rows.
Without it the prompt runs position by position under the default tier word. `--top 0` prints only the greedy id.

Hy4 uses the checkpoint's next-token head when present and keeps the lookup/copy proposer available.
The CLI and HTTP service automatically discover the DFly2 block shard beside the pack and price it with
the shared [per-regime selector](../../architecture/09-speculative-decoding.md#per-regime-drafter-selector). Use `--dfly FILE` to name the shard, `--dfly off` to omit it, or
`--no-mtp` to disable speculation. The CLI also accepts `--dfly-arm only` to run the block drafter with
lookup as fallback when the block has no room. The tensor pair uses the same arms, with DFly2 on rank 0.
A layer split uses the shared pipeline's copy proposer, since each rank owns only part of the model.

## Tier defaults

| Tier | HIP prefill and head | Speculation |
|---|---|---|
| EXACT (BASE reference) | Position-by-position prompt on one node unless a window is requested. HTTP layer pairs keep the verify-row prompt and exact head. | Bundled MTP and DFly2 when present, plus lookup on one node or TP. Copy on layer splits |
| FAST (model preset) | Qualified batched prompt, Q8 head copy and one-node MHA prefill in the measured regimes | Bundled MTP and DFly2 when present, plus lookup on one node or TP. Copy on layer splits |
| TURBO | Admitted FAST rows | Bundled MTP and DFly2 when present, plus lookup on one node or TP. Copy on layer splits |

On HIP, `STRIX_HY4_HIP_TAIL_VERIFY=1` batches the final 1–15 prompt tokens
on whole-model ranks with verify workspace. Each pass commits up to eight rows
within the configured capacity. Set the same value on both TP ranks.
The default is `0` (single steps) pending bitwise logits and state checks.

The FAST one-node prompt schedule can use 2,048 or 4,096 rows according to the regime.
Each distinct routed expert is read once per eligible multirow verification window in
all tiers. `STRIX_HY4_ROWS_EXPERT_UNION=0` restores per-row dispatch. Verify
windows batch Engram and indexer token-key launches per layer with per-row bit
identity. Set `STRIX_HY4_VERIFY_WINDOW=0` to restore the per-row launches. Fused
hyper-connection mix + collapse + RMSNorm (`src/core/hc_collapse_rms.hpp`, `STRIX_HY4_FUSED_HC=1`
by default; `=0` restores unfused launches) removes 168 kernel launches per pass
(`−0.30..−0.50 ms` at 6 layers on `gfx1151`, bit-identical). On TP2 greedy verification,
`STRIX_HY4_TP_VERIFY_SPLIT_HEAD=1` (default on; both ranks must agree, `=0` restores the
full head) splits the LM head across ranks with an exact 8 B/row finite argmax join
(`−3.1 ms` constant at `R=1..8` TP2 loopback, `vocab=120,832`). The HIP prefill
A8 producer and the Q8 and prefill store epilogues are on where admitted. The sparse
flash kernel (`src/attn_core/sparse_flash_wmma.hpp`) rolls `V^T` gather passes when
`kGPass > 2`, eliminating DSA half-head register spills (`0.5760 → 0.3923 ms`). The
EXACT Cauchy-Schwarz screened greedy LM head is enabled by default on single-node CUDA
and HIP greedy decode when VRAM headroom allows (`STRIX_HY4_SCREENED_LM_HEAD=0` or
`STRIX_SCREENED_HEAD=0` disables; reset under TP2). The proposed IU4 attention pack remains pending. Two whole-model workers can use the
[replica router](../../engine/serving/serving.md#replica-routing).

On single-node CUDA with `--slots` above one, `STRIX_HY4_CUDA_PREFILL_SLICE` caps prompt rows
per pass while another slot decodes. Unset or `0` keeps full-context calls. For example,
use `--prompt-rows 512` with `STRIX_HY4_CUDA_PREFILL_SLICE=1024` to yield after two
512-row chunks. Positive caps must be multiples of the resolved CUDA chunk size.
Caps at or above context leave scheduling unchanged. Device parity and latency are pending.

For CUDA whole-graph trunk decode and verification, `STRIX_HY4_CUDA_SHORT_MLA_BUCKETS=1`
rounds dense prefixes up to 128, 256, 384 or 512 keys. Each bound uses a separate
graph and retains the 64-key split order and sliding-window limit. The default
(`0`) keeps one 512-key bucket pending bitwise and performance checks on RTX PRO 6000.

### Pair launch

Two nodes (rank 0 holds the embedding and layers [0, K); rank 1 holds layers [K, 42) and the head; K defaults to 21):

```
node A: strix-hy4-rank PART1.gguf PART2.gguf --rank 0 --pair-placement layers --peer NODE_B --ids-file prompt.ids --gen 128 --context 4160 --prompt-rows 1024
node B: strix-hy4-rank PART1.gguf PART2.gguf --rank 1 --pair-placement layers --peer NODE_A --ids-file prompt.ids --gen 128 --context 4160 --prompt-rows 1024
```

`--transport usb4auto|usb4gpu|tcp` picks the link (default `usb4auto`). `--cut K` moves the split. The pair needs a
window width: `--prompt-rows R`, or a calibration `--window-costs ROWS:MS,...` (half-window milliseconds per width,
measured on the deployment) from which it picks the width with the shortest pipeline wall.
Keep `--pair-placement layers` for a fixed cut. Without a pin, the automatic planner can select tensor
parallelism. With `--deploy FILE`, both execution and `--deploy-check` check the selected pair topology
and context against the deployment inventory. A pair needs device facts for both ranks.

Exact tensor-parallel decode (both nodes hold the whole pack and split every decode step):

```
node A: strix-hy4-rank PART1.gguf PART2.gguf --tp-rank 0 --tp-rates 217,217 --ids-file prompt.ids --gen 128 --context 4160 --prompt-rows 1024 --top 0
node B: strix-hy4-rank PART1.gguf PART2.gguf --tp-rank 1 --tp-rates 217,217 --ids-file prompt.ids --gen 128 --context 4160 --prompt-rows 1024 --top 0
```

Attention is split by heads, o_proj, the layer-0 FFN, the shared expert and the head by rows, the routed experts by
slot (8 + 8 of the 16); 128 all-gathers per token (`3,854,336 B/rank` in TP2; `include/strix/hy4/placement.hpp`
aligned with runtime `strix::hy4::tp::step_count`) on the shared pair gather link (`--tp-transport`, default
`usb4auto`) join the shares. Every split output is a whole result of the same kernel and the joins are
concatenations, so the ids equal one node. At start-up both ranks measure the link and the shared split planner prints
`tp placement:`; it refuses the pair when the pair is predicted slower (`--tp-force` runs it anyway, `--tp-trip-us`
replaces the measured trip).

For a windowed TP prompt, `--prefill-route auto` selects the shared layer-stage ring
when its cost rule admits it. `--prefill-route one` prefills independently on each rank.
Set `STRIX_HY4_TP2_LAST_ROW_ONLY=1` on both HIP ranks to try transferring only
the final prompt hidden row for DFly2. A serial tail supplies that row locally.
The default is off. MTP and combined feeds retain all rows on both ranks.

The pair ring uses `--prompt-rows` by default. Set `STRIX_HY4_RING_AUTO_WIDTH=1` on
both ranks to try equal windows of 256 to `--prompt-rows` rows, aligned to 8 rows.
The ring tries the minimum window count per rank and then one more per rank.
If neither divides the prefix evenly at an admissible width, it keeps the configured
width. The step tail is unchanged. Two-rank HIP parity and speedup at 2K, 4K, 6K
and 12K remain unverified.
Both routes enter the same TP decode with each rank's cache and the drafter input in
place. Expanded sliding attention reads the retained BF16 rows on the current owner and packs the
latent once for both K and V. [Pair prefill and measured regime](../../engine/prefill/pair-prefill.md#layer-split-prefill-before-tensor-parallel-decode).
On `strix-hy4-rank`, `--stage-map` with `--stage-world W` also supports `world=3` local stage-map
emulation via `prime_stages_local` (`src/hy4/hip/hy4_hip_prime.hpp`); multi-node `--stage-map`
requires `--stage-world 2`, and TP3 remains disallowed.

Before the first collective the two ranks exchange their placement decision (the form and a hash of the measured
receipt reference) and both refuse at start-up when they differ, for example when only one rank was given the
deployment receipt.

### Serving routes

| Placement | Native server options | Request capacity |
|---|---|---|
| One node | `--ctx N`, optional `--vision PATH` | One slot by default. `--slots N` requests more. |
| Layer pair | `--pair-cut L --rank R --transport usb4auto` | `--slots N` from 2 to 8. Rank 0 serves HTTP. |
| Tensor pair | `--tp2 --rank R --transport usb4auto` | One slot. Rank 0 serves HTTP. |

Pass the first shard of the declared GGUF split as `--asset PART1.gguf` and keep
the other shard beside it.

`strix-serve --model hy4_flash --asset PART1.gguf -- --ctx 4096 --slots 8` admits up to eight resident
requests on one device. A packed pass admits up to eight verification rows per slot. Q8 projections
process a wider aggregate in windows while the slots keep one commit boundary. FAST expanded-MHA
prompt attention (`pf_mha`) remains limited to one slot. With multiple slots the resolver selects exact
prompt attention and reports the reason. An explicit `STRIX_HY4_PF_MHA=1` is refused at startup.
The single-slot serial route accepts seeded sampling. Logit transforms require a cohort route.

One-slot serving resolves the FAST prompt-window cells (`prompt_rows`, `pf_mha`) at the longest prompt of
their gate band (32,568 tokens on gfx1151) and chooses the prompt route per request: a prompt inside the
band runs the prompt windows, as the rank binary does for it, and a longer prompt of a larger `--ctx` runs
the verify rows. Before, a context beyond the band (the pack's `context_length` is the default) declined
those cells for every request. EXACT, an explicit `--prompt-rows`, several slots, the layer pair and the
tensor pair keep their resolution. `STRIX_HY4_SERVE_PROMPT_BAND=0` restores the resolution at the longest
admitted prompt. Startup prints the band when it applies.

On one node, `--vision PATH` (checkpoint dir, safetensors shard, or GGUF mmproj; refused with `--pair-cut` or `--tp2`)
binds served vision through `make_vision_stack_from_path` (`src/hy4/serve/hy4_serve_vision.hpp`) and `bind_api`
(`src/hy4/serve/session_service.cpp`), wiring all 8 embedding sites, all 12 RoPE sites, and `[12, 10, 10]` split-table
M-RoPE (`include/strix/vision/mrope.hpp`); text-only prompts stay bit-identical.

On one node, DFly2 discovery and `--dfly FILE|beside|off` also apply with multiple slots.
While one request is active the selector can use that slot's DFly2 arm. Each slot shares its own
target KV with its draft layers and retains its last committed hidden row and sparse key selections.
With a second active request the service records `hy4-dfly-requires-one-active-lane` and uses the
ordinary packed policy. DFly2 becomes eligible again when the other requests drain. Inspect
`speculation.block_source`, `speculation.block_max_live` and `profile_declines` for the policy.

On a layer pair, pass the same `--pair-cut L --profile exact --prompt-rows 0 --slots 2`
on both ranks for the reference route, with `--rank 0|1 --transport usb4auto`.
Native options go after the shell's `--` separator. An explicit
`--prompt-u32 FILE --max-tokens N` on the leader runs one greedy request through that same route
and prints the full generated IDs. Under `--profile fast|turbo`, an explicit `--prompt-rows R` or
`STRIX_HY4_PROMPT_Q8_F16=1` (both ranks) runs each prompt in windows of `R` rows over each rank's layer range, the
window's hidden rows crossing the link per window (the one-node window plan, so the one-node bits at the same `R`);
the EXACT tier and the FAST default keep the verify rows. Startup prints `hy4 serve layer pair prompt=...` on stderr.
The served layer pair reads the exact head in every tier; `--head-q8 1` is refused there.
`--prefix-cache-mb` and `--sessions` bind lane retention on one node (capturing MTP and DFly2
drafter state with the shared lane home) and on the layer pair; the tensor pair refuses
them by name.

On a tensor pair, pass `--tp2 --rank 0|1 --transport usb4auto` on both ranks with the same tier word.
Set `STRIX_HY4_TP_DEVICE_EXCHANGE=1` (default `false`) for opt-in `DeviceExchange` A/B with `--transport usb4gpu`;
startup output and `/v1/effective-config` report the real `gather_route` (`include/strix/pair/gather_link.hpp`,
`src/hy4/serve/hip_session.cpp`).
It serves one slot. `--prefill-route auto|one|stages|ring` (also `STRIX_HY4_TP_PREFILL_ROUTE`) selects
the TP2 served prompt route, including context-parallel window-ring prefill (`include/strix/pair/window_ring.hpp`)
with cooperative cancellation (`auto` uses `ring` when the prompt has at least two full windows of
`>= 256` rows, else one-node prefill on each rank). Only rank 0 loads the next-token block for HTTP drafting (the `STRIX_HY4_TP_DRAFT=0`
form of the CLI). Rank 0 can also use DFly2 when its shard is found beside the pack, and lookup.
The two ranks agree on the decode route in the pair hello. Both run every verification pass and
commit the same rows. Rank 0 retains the final prompt scores for requests that need them, including
first-token logit transforms. The sampler and transforms are local to the request. The next greedy
request starts from the first maximum. Both ranks price verification once at startup using two
plain tensor-parallel probes and the agreed link measurement. Within two verify windows of the
context end the lane verifies one row per pass (same ids). A rank 0 prefill failure aborts the pair link instead of
leaving rank 1 in its gathers. `--no-mtp` or `STRIX_MTP=0` turn speculation off on every route; `STRIX_HY4_TP_SERVE_SPEC=0` (both ranks)
restores the plain tensor lane alone. `--profile fast|turbo`, `--prompt-rows R` and `--head-q8 0|1` resolve the
one-node cells, as `--tp-rank` does: each rank runs the whole prompt in windows and every decode step is a
tensor-parallel step. Startup prints `hy4 serve tp2 ... speculation=... [priced step_ms=... trip_ms=... gathers=...
link=...] prompt=... head=...`. Tensor-parallel ranks
refuse `STRIX_HY4_PROMPT_Q8_F16` and a rot-lut pack that covers the head.

`STRIX_HY4_SELECT_RADIX3=1` enables experimental three-pass selection on ordered prefill group keys.
Ties favor lower indices. The default segmented selector remains in use when disabled.
`STRIX_HY4_SKEYS_TILE=256` independently limits prefill score and histogram scratch to 256 rows
(default 0, full window). Both options await device parity and timing checks.

`STRIX_HY4_PF_INDEX_WMMA=1` opts into experimental BF16 WMMA group scoring for indexed prefill
on gfx1151 wave32. Windows need at least eight sparse rows and more visible groups than the
selection budget. The scorer recomputes candidates around the cutoff in scalar order and uses
the existing lower-index tie break. The default remains off pending selection and timing checks.

Under `--profile fast|turbo`, `STRIX_HY4_PF_ROUTER_WMMA=1` (lever `pf_router_wmma`, identity `router-f16-wmma-v1`)
computes the prompt windows' MoE router logits on the shared dense FP16 WMMA core
([`src/moe_core/router_f16_wmma.hpp`](../../../src/moe_core/router_f16_wmma.hpp)): an FP16 copy of each FP32
`ffn_gate_inp` (3 MiB per layer) is made at load and a row whose FP16 product overflows is recomputed on the exact
chain form. Selection, bias and weights are unchanged. The lever is explicit opt-in until its FAST gate and timing
receipt; EXACT refuses it, and a router compacted by `STRIX_HY4_ROUTER_BF16=1` keeps the exact rows path. The
[2026-12-11 results](../../../README.md#results) report a FAST TP2 HTTP device run
on USB4 with token IDs matching `--no-mtp`. The evidence applies to the reported greedy workload.
Sampled-request parity on the device pair and broader serving qualification remain pending.

### CUDA NVFP4 rounding

On CUDA, `STRIX_HY4_CUDA_INLINE_ROUND` (default `1`; set `0` to fall back to separate launches) folds the
requested BF16 rounding into the final NVFP4 projection store for TURBO decode and verification (1–8 rows).
Column bias precedes rounding. Promoted in `W13-311` on RTX PRO 6000 (exact 256/256 parity:
`0138c19fc734` Code / `8f15e1e159d0` Edits): Code Plain `+2.33%`, Edits Plain `+2.35%`, Edits DFly2
`213.395 -> 215.855 tok/s` (`+1.15%`), Code verify pass `13.93 -> 13.54 ms`.

### CUDA Engram worker priority

On CUDA, `STRIX_HY4_CUDA_ENGRAM_RT_PRIORITY` (default `1`; set `0` to leave default OS thread priority)
raises the async Engram worker thread priority (with a non-fatal warning on failure). Promoted in
`W13-312` on RTX PRO 6000 (exact 256/256 parity: `0138c19fc734` Code / `8f15e1e159d0` Edits):
Plain `102.55 / 102.50 tok/s`, Edits DFly2 `216.10 tok/s` (`+0.07 tok/s`).

### Rot-lut pack (explicit draft)

`STRIX_ROT_LUT_PACK=PACK` (unset by default; FAST or TURBO by the pack's first gate) binds a checked rot-lut pack
through the shared [family binding](../../engine/rot-lut-pack-binding.md). On one node or with `--pair-cut`, the
`hy4.1` HIP forward binds dense projections and the output head (rot-lut4/6) and routed experts (rot-lut275/325).
The server rejects `--tp2` when a pack route is bound. The rank holding the head uses the pack's `output.weight`
for decode, verification and the last prompt row. Drafter heads keep the checkpoint rows.
The served execution identity carries the pack identity. This draft has host checks
and a `gfx1151` compile only, with no device execution, quality gate or timing yet, so it stays an explicit opt-in.

## Measured

### Strix Halo decode

These Strix Halo measurements use Radeon 8060S graphics, 128 GB per node and factory power limits.

Measured on `697e0a9296`, 2026-11-30. CLI in FAST with default settings, one request and up to 256 output
tokens. Hy4 uses BASE as its reference. Prose prompts.

| Model | Hardware | Drafting | Prompt (tokens) | Default (tok/s) | Plain (tok/s) |
| --- | --- | --- | --- | ---: | ---: |
| Hy4-flash | 1 node | Drafter | 2,048 / 8,192 / 32,500 | 24.9 / 25.3 / 26.8 | 17.0 / 17.0 / 16.9 |

Measured on `42fd3c3f7e`, 2026-11-30. CLI in FAST with default settings, one request and up to 128 output
tokens. Hy4 uses BASE as its reference.

| Model | Hardware | Drafting | Prompt (tokens) | Default (tok/s) | Plain (tok/s) |
| --- | --- | --- | --- | ---: | ---: |
| Hy4-flash | 1 node | Drafter | 2,048 / 8,192 | 23.9 / 24.1 | 17.0 / 17.0 |
| Hy4-flash | USB4 pair | Drafter | 2,048 / 8,192 | 31.1 / 28.6 | — |

Pair-to-one-node scaling with default drafting, in prompt order. Hy4-flash 1.30× / 1.19×.

### Strix Halo prefill

Measured on `42fd3c3f7e`, 2026-11-30. FAST with default settings except where marked TURBO. Measured
pairs used host-only USB4 transport with the 2bq layout. CLI rows at 32,500 tokens come from one run.
HTTP runs discarded warm-up.

| Model | Hardware | Route | Profile | Prompt (tokens) | Prefill (tok/s) |
| --- | --- | --- | --- | --- | ---: |
| Hy4-flash | 1 node | CLI | FAST | 2,048 / 8,192 / 32,500 | 822.3 / 782.3 / 735.5 |
| Hy4-flash | USB4 pair | CLI (layers) | FAST | 2,048 / 8,192 / 32,500 | 818.0 / 1,354.1 / 1,326.3 |

Pair-to-one-node scaling in table prompt order. Hy4-flash 0.99× / 1.73× / 1.80×.

### Earlier measurements

Class (see [Arithmetic class](#arithmetic-class)): the default-path line is BASE; the table rows use the FAST lever
`prompt_rows` and are unqualified. Q4_K_M pack; Strix Halo nodes with 128 GB each;
the pair is the layer split at cut 21 over USB4. Each row is one run of the runner per configuration (cold = first
prompt after load, warm = the same prompt again in the same process with `--repeat 2`).

Default path (prompt position by position, the qualified prompt path), one node: a 256-token prompt in 15.77 s
(16.2 tok/s, 61.6 ms per position), then 32 greedy ids at 16.1 tok/s.

Batched prompt (`--prompt-rows`, the `fast` row; NOT qualified: logit gate code PASS / prose FAIL, so it runs only when
set explicitly or with `--allow-pending` and the run is stamped `unqualified: prompt_rows`). The pair always runs the
batched prompt (it does not start without a window width), so every pair figure is in this class. tok/s of the prompt,
32 greedy ids after it. Synthetic prompt: a sequence of about 66 tokens repeated up to the prompt length, so the
Engram rows the prompt reads are almost all repeats and a real-text prompt is slower than these rows:

| prompt tokens | one node, 2048-row windows (cold / warm) | pair, cut 21 (cold / warm) |
|---|---|---|
| 4096 | 526.2 / 542.0 | 738.8 / 761.8 (1024-row windows) |
| 16384 (the 4096-token prompt four times) | not measured | 901.8 / 909.2 (2048-row windows) |
| 32768 (the 4096-token prompt eight times) | not measured | 955.3 / 957.8 (2048-row windows) |

At 4096 tokens the pair reproduced the one-node greedy ids and last-position logits digest.

The layer split does not speed up decode: for one token the two halves run one after the other, and the hop adds to
it. Decode reads about 9.7 GiB of weights per token, so one node is close to its memory-bandwidth floor.

Exact tensor-parallel decode (1024-token prompt, 128 greedy ids, device greedy pick, host-staged gather route), one
node | pair | one node in one sequence: 16.52 | 19.92 | 16.51 tok/s (step median 60.5 | 49.9 | 60.5 ms); the pair's
ids equal one node's on both ranks (and 300 of 300 in a longer run). Each rank reads about 56 % of the one-node
bytes per token; the rest of the step is the 128 gathers.

### Historical one-node results

The following CLI runs used plain decode on one node on 2026-11-25. The explicit prompt widths shown in the
table were controls for that build. The main results page has the later measurements with default MTP.

| Model | Hardware | Route | Decode mode | Profile | Prompt (tokens) | Decode (tok/s) | Prefill (tok/s) | Main |
|---|---|---|---|---|---|---|---|---|
| Hy4-flash | 1 node | CLI | plain | FAST (default, BASE reference; prompt rows 4096 by the tier) | 1,024 / 8,192 | 1K 17.5, 8K 14.25 | 1K 602, 8K 755 / 782 | `ca2de6ae8` |
| Hy4-flash | 1 node | CLI | plain | FAST, prompt rows 2048 set by hand | 2,048 / 8,192 / 32,500 | 16.9–17.0 | 2K 689–810, 8K 721–766, 32K 699 / 693 | `ca2de6ae8` |
| Hy4-flash | 1 node | CLI | plain | `exact` (BASE; prompt position by position) | 2,048 | 15.75 | 15.2 | `ca2de6ae8` |
| Hy4-flash | 1 node | CLI | plain | `exact` (BASE), prompt rows 2048 set by hand | 8,192 / 32,500 | 16.5–16.6 | 8K 687–723, 32K 661 (one run) | `ca2de6ae8` |
| Hy4-flash | 1 node | CLI | plain | TURBO (prompt rows 4096 by the tier) | 8,192 | 15.65 | 739 / 728 | `ca2de6ae8` |

## Tests

| test | needs weights | checks |
|---|---|---|
| `strix-hy4-tokenizer-tests [PACK]` | no (optional first part, header only) | split rule; with the pack: vocabulary, special ids, whole-vocabulary texts |
| `strix-hy4-chat-tests` | no | model card example, efforts, preserved reasoning, tools and response order, dialect, parser |
| `strix-hy4-host-ref-tests [PACK]` | no (synthetic weights) | end-to-end synthetic run, determinism, window boundary, indexer fallback, router, Engram rows |
| `strix-hy4-hip-plan-tests [PACK]` | no | stage table, cache plan, alternating window owners, prompt allocation, pair cut and window picker |
| `strix-hy4-slot-engine-tests` | no | packed row widths, slot ordering, commit, discard and retry |
| `strix-hy4-placement-tests` | no (byte table fixture) | layer placement over the pack's component bytes |
| `hy4-serve` | no | admission, effective configuration, seeded sampling, transformed first tokens and streaming |
| `hy4-audit-host` | no | host resolver and execution contracts |
| `hy4-long-gate` | no | synthetic capture validation and null movement (requires Python) |

All of them run in the public host CI. `STRIX_HY4_GGUF` (CMake cache) passes the first pack file to the tests that
accept it; only its header is read.

## Hy4.1-flash

`models/hy4.1-flash.toml` (compiled into `include/strix/model_data/hy4_1_flash.hpp` and registered
in `models/registry.toml`) binds Hy4.1-flash onto the same Hy4 family stack:

- **Shared vision & served multimodal**: both `models/hy4-flash.toml` and `models/hy4.1-flash.toml` declare
  `[vision]` on the shared Hy4 vision stack (`src/hy4/vision/hy4_vision.hpp`,
  `src/hy4/serve/hy4_serve_vision.hpp`). One-node serving accepts `--vision PATH` via
  `make_vision_stack_from_path` and `bind_api`, wiring 8 embedding sites, 12 RoPE sites, and
  `[12, 10, 10]` split-table M-RoPE (`include/strix/vision/mrope.hpp`) with bit-identical text-only execution.
- **`compressed-tensors` INT4 g128 & HF map**: `include/strix/weight/compressed_tensors.hpp`,
  `src/weight/compressed_tensors.cpp`, `include/strix/weight/formats/int4_g128.hpp`, and
  `src/moe_core/grouped_int4_g128.hpp` implement the INT4 g128 codec and expert reference,
  supporting fused rank-3 `experts.gate_up_proj_packed`/`down_proj_packed` plus per-expert rank-2
  layouts and FP8 128×128 BF16/F16/F32 scales (distinguishing `.weight_scale` from `.weight_scale_inv`,
  rejecting ambiguous presence of both). The HF map (`include/strix/weight/hy4_hf_map.hpp`,
  `src/weight/adapters/hy4_hf.cpp`) is verified read-only on 109 real `Hy4.1-flash-INT4` shards
  (1,556 tensors, 0 errors; `tests/wfmt/hy4_int4_pr9_tests.cpp`).
- **DFly2 v4.1**: `include/strix/weight/hy4_dfly_map.hpp`, `src/weight/adapters/hy4_dfly.cpp`,
  `src/hy4/ref/hy4_dfly_ref.cpp`, and the shared `block_chain` core
  (`include/strix/spec/block/block_chain.hpp`, `src/spec/block/block_chain.cpp`,
  `src/spec/block/block_chain_hip.hpp` — with aliasing `__restrict__` UB dropped alongside GCC 15
  `-Werror=shadow` test fixes — wired into HIP in `src/hy4/hip/hy4_hip_dfly.inc`) support
  DFly2 v4.1 (`sample_from_anchor=true`, `block=7`, official sidecar
  `official/model-00132-of-00132.safetensors` with 91 BF16 tensors).

## Open points

- The pack stores the Engram table as one byte per value with no scale; the reference model round-trips each row
  through FP8 with a per-row scale. The norm that follows removes the scale except through its epsilon.
- The batched prompt windows (`--prompt-rows`) are not qualified: their logit gate against the position-by-position
  prompt passed on code and failed on prose. `--profile fast` leaves them pending (they run only when set explicitly
  or with `--allow-pending`), and every run that uses them prints `unqualified: prompt_rows`. The pair always runs
  the batched prompt. Decode is the same under every tier word.
