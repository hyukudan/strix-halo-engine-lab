# Optimizations

<a id="hip-model-verification-trials"></a>
### HIP verification and scheduling controls

`STRIX_MM_COPY_VERIFY_ROWS=8`, `16` or `32` selects the single-slot MiniMax cohort trial for greedy context-copy verification. The value caps the target window, including its pending row. The wider target uses successive eight-row tiles and commits the matched prefix through the existing verifier. Both ranks need the same setting. Unset or `0` keeps route selection automatic.

`STRIX_MM_PF_MSA_LAZY_RESCALE=0` runs the always-rescale schedule in MiniMax row-group flash prefill. The existing lazy schedule remains the default within flash mode 3. That mode carries its own numerical profile.

`STRIX_HIP_CONTROLLER_R1_WIDE=1` increases grid parallelism for Inkling's two-launch HIP controller at one row. Set `STRIX_HIP_CONTROLLER_SITE=0` to select the two-launch route. The wider grid is opt-in.

`STRIX_INK_PACKED_PROJECTIONS=1` uses the shared packed attention projections for multi-member Inkling HIP prompt groups with the repacked expert image. The trial is off by default.

<a id="platform-fast-capture-nonfinite"></a>
### FAST candidate failure capture

`fast_logit_gate.py seal --capture-nonfinite` retains sealed candidate logits so that a valid paired FAST comparison records a nonfinite candidate as FAIL. Add the same switch to `witness` if needed. Omit the switch to refuse nonfinite dumps at sealing. This host-only qualification option changes no engine arithmetic or defaults.

<a id="platform-fast-null-control-witness"></a>
### FAST null control evidence

`gate_v2.py qual --null-control-witness WITNESS.json` checks that the launcher recorded the same binary, model and numerical configuration for the reference and each order-only null. It binds the control to the consumed logits and, for head dumps, to the full prompt IDs. This explicit gate option requires launcher evidence and preserves engine defaults.

<a id="platform-fast-frozen-qualification"></a>
### Preregistered FAST gate evidence

`gate_v2.py qual --frozen-qualification PLAN.json SHA256` binds the scored case set, content classes and token IDs to a published digest. It evaluates each reference against the plan's historical NLL distribution for that class, including when the new batch has fewer than three windows. The plan can also require a numerical envelope for each witnessed null before it can relax acceptance limits. This host gate option preserves engine defaults.

<a id="platform-fast-document-uncertainty"></a>
### Document-cluster dNLL uncertainty

`gate_v2.py qual --document-uncertainty` reports an additional pooled dNLL standard error from independent documents declared in the frozen plan. This option is diagnostic and preserves the gate's row-based verdict.

<a id="platform-fp8-tail-guard"></a>
### Inkling 2 Mini HIP grouped route carries the sparse plan

`STRIX_HIP_MOE_ROUTE_PLAN` (default on, exact): on the HIP grouped MoE decode, the sparse expert plan runs as the epilogue of the fused BF16 router/top-k launch (the last-arrival block builds the plan), so one launch replaces router + plan. `STRIX_HIP_MOE_ROUTE_PLAN=0` launches the plan separately as before. The fused router/top-k (`STRIX_HIP_MOE_ROUTE_TOPK`) is on by default on the grouped path (ids E/F equal); the ungrouped packed path keeps it off unless `STRIX_HIP_MOE_ROUTE_TOPK_UNGROUPED=1`. The fixture checks the fused bytes equal router + separate plan.

### Inkling 2 Mini HIP one-launch folds (default on, exact)

Each fold keeps the reply bits of the separate launches and has a switch to turn it off: `STRIX_HIP_TAIL_READOUT` (the next residual readout as the O-projection tail's last-block epilogue; the epilogue also stores the next layer-input norm), `STRIX_HIP_CONTROLLER_SITE` (the one-row controller site q/k/v + down -> gate as one launch), `STRIX_INK_HIP_RMS_SET` (the norms of one site as one launch; prefill), `STRIX_SCREENED_HEAD_PICK_FOLD` (the screened head pick in pass 2), `STRIX_HEAD_RESCORE_SELECT_FOLD` (the rescore select in its histogram), `STRIX_HEAD_RESCORE_SCATTER_FOLD` (the rescore scatter as the pass-2 epilogue) and `STRIX_HIP_EMBED_NORM_FOLD` (the decode embedding gather as the embed-norm prologue). `=0` restores the separate launch.

`STRIX_SCREENED_HEAD_PASS1_ILP2=1` opts into paired weight loads in HIP screened greedy pass 1 when a wave handles one row for one activation. The lane keeps one accumulator in unit order. The default (`0`) loads one unit at a time. Restart before comparison. Grouped activations and sampling retain their original schedule. Device identity and speed are pending qualification.

`STRIX_HIP_STEP_EPILOGUE` (default on, exact) runs the captured one-row attention step with the output gate as the
attention output store's epilogue and the split merge inside the flash. It removes the gate and combine launches. The
fold applies only to BF16 attention layers. FAST and TURBO bind the low-bit attention pack and therefore keep
the incumbent step. On gfx1151 with EXACT, a p5k prompt and 256 generated tokens, decode fell from 8,512 to 8,498 ms
with identical ids. `=0` restores the separate launches. `STRIX_HIP_STEP_PROLOGUE=1` (default off) also folds the
grouped glue into the step. Its fused kernel called the step binding out of line, which kept the kernel arguments in
private memory. On gfx1151 it used 256 VGPRs and 480 bytes of scratch, and decode with it was 6.8 % slower. With the
binding inlined, the kernel uses 244 VGPRs and no scratch, and every other kernel compiles to the same instructions.
The device A/B on that kernel (gfx1151, EXACT, p5k prompt, 256 generated tokens, identical ids and logits) still
loses: 8,669.4 ms with the prologue against 8,506.9 ms without, +1.9 %. The cause is the grouped glue, which runs
serially in every work-group of the fused flash (`src/attn_core/prepared_gqa_glue_hip.hpp`). The prologue stays
default off.

### Inkling 2 Mini HIP split residual schedule (turbo-wide plain, same bits)

`STRIX_HIP_RESIDUAL_SPLIT=1` runs the one-row decode residual readout and the read+norm transition on eight workgroups
(`core::residual_mix::launch_transition_split`): each workgroup reduces the virtual lanes `l == g (mod 8)` of the
one-block halving tree, a grid barrier publishes the partial slots and every workgroup finishes the last three levels
in the same order, so the stored rows equal the one-block launch bitwise (HIP transition fixture).
The turbo-wide plain set binds it (same token ids as off); `=0` restores the one-block launches. Being bit-equal, it
may also serve FAST and EXACT once their identity runs are recorded.

Opt-in, bitwise schedule (pending its device identity and timing check): `STRIX_HIP_CONTROLLER_ROW_TILE=2|4|8` runs the HIP fused controller of a multi-row visit (up to 64 rows) over row tiles: each down and gate block loads its weights once per tile and runs the rows of the tile in order, the last tile holding the remainder. Every row keeps the per-row chains and final norm, so the stored values are those of the per-row launches. Unset or `1` keeps the per-row launches.

### FP8 attention tail guard

The shared `live_tile_keys` guard bounds valid positions before reading an aligned E4M3 shadow tile. Its host oracle covers stale finite scales and nonfinite tail bytes. Device conformance and binding to the launched attention paths are pending.

<a id="platform-numerical-identity-options"></a>
### KV and numeric identity options

The shared resolver offers explicit `ExactOverride::require_native`. The active MiniMax rank receipt reports the resolved product tier and uses native KV. `SamplingPolicyIdentity::canonical_zero_v2` normalizes both signs of zero when hashing a policy. `NanMode::quiet` exposes quiet signaling-NaN decoding for formats that choose that policy. These API options require a binding and a versioned identity before use in a product.
<a id="pair-startup-contract"></a>
### Shared two-rank startup contract
GLM and MiniMax rank and serve, DeepSeek pair serve, and Hy4 rank send a versioned
304-byte startup record in each direction. Bindings compare executable and model
content, GPU architecture, route and profile, and the fields that govern the
entry point's frame layout. Each peer refuses a mismatch before model traffic.
Hy4 also binds teacher-forced continuation IDs. The existing GPU-direct
bootstrap compares the communicator route policy before route calibration.
Resource offers can differ and are resolved by their admission policy.
[Shared record](../include/strix/pair/handshake.hpp) · [Host cases](../tests/pair_lockstep_tests.cpp).
<a id="pair-half-sum-wire-contract"></a>
### Shared GLM and MiniMax half-sum wire contract
The shared schedule describes two FP32 half-sums per layer and a final argmax.
Each engine supplies its tag vocabulary and trailer identity. Host traces cover
both ranks, decode at 1 and 8 rows, prefill at 32 rows, and inline and deferred
CRC. The extraction preserves frame bytes and message counts.
[Implementation](../src/xport/half_sum_wire.hpp).
<a id="pair-state-staging"></a>
### Shared pair handoff staging
The Qwen pair handoff binds the shared two-slot pinned staging implementation
with its existing piece capacity. The wire programs retain their ordering and
copy fences. Host fixtures cover both copy directions, trailing short pieces,
failed receipts and state ownership.
[Implementation](../src/xport/hip_state_staging.hpp).
<a id="pair-split-phase-plan"></a>
### Explicit split-phase pair planning
Callers supply prefill and decode estimates and a named transition with link,
time and per-rank peak memory requirements. The planner checks matching device
and calibration evidence and budgets the transition before comparing the whole
request against one device. The returned receipt is a prediction. Production
selection requires a bound runner and a same-regime device receipt.
[Planner](../include/strix/pair/planner.hpp) · [Host cases](../tests/pair_planner_tests.cpp).
<a id="glm-served-fast-band-parity"></a>
### GLM FAST band admission for one active serving lane
The pair server and rank entry point resolve `pf_wmma` through the same selector.
An eligible, fresh, whole text prompt takes the existing FAST band of 2,049 to
8,192 rows with one actual lane, an admitted 8,192-row workspace, and the measured
route. Slot reservation is independent of that lane count. `STRIX_GLM_PF_WMMA=0`
turns the bundle off. Server timing and same-identity native checks are pending.
[Band receipt](#glm-pf-wmma-x) · [Resolver](../src/glm/load/glm_rank_defaults.hpp).
<a id="minimax-pair-transport-capabilities"></a>
### MiniMax pair transport capability parity
`STRIX_MM_USB4_CAPS` accepts `streams,joint,ready,deferred-crc,chunks,crc-overlap,gpu-lean`
as comma-separated explicit capabilities on negotiated USB4 transports. Rank and
serve report the same effective mask and supply it to both the opener and the
communicator. Unset selects every capability on a negotiated USB4 transport;
`none`, an empty value or the baseline leave the mask at zero. Joint calibration also
requires `STRIX_DIST_USB4_CALIBRATE=joint` and eligible links. Native timing and
qualification are pending for the new serving cells.
[Resolver](../src/minimax/engine/mm_defaults.cpp) · [Parity cases](../tests/serve_cli_parity_tests.cpp).
<a id="usb4-host-transport-opt-ins"></a>
### USB4 pair transport defaults (single CRC, pipelined chunks, weighted parts)
Switches on the shared pair transport. On by default since their two-node USB4 device receipt
(clean link integrity, identical tokens, a faster handoff): `STRIX_DIST_SINGLE_CRC=1` and
`STRIX_DIST_HOST_PIPELINED=1` (one CRC pass and unacknowledged-at-return chunks in the chunked
host pipeline, sealed per collective), `STRIX_DIST_HOST_CHUNK_BYTES=4194304`,
`STRIX_DIST_USB4_SMALL_RESEND=0` and `STRIX_DIST_USB4_EAGER_OWN=1` (small messages without a
copy, links owned by the eager loop), `STRIX_DIST_USB4_FAST_CABLE_FIRST=1`,
`STRIX_DIST_GPU_WEIGHTED=1` (per ring on mixed layouts) and `STRIX_DIST_GPU_SCATTER_FENCE=release`. Their controls include
`=0`, `SMALL_RESEND=1`, `HOST_CHUNK_BYTES=1048576` and `SCATTER_FENCE=seq_cst`.
Cached DMA-BUF sends require `STRIX_DIST_GPU_EVENT_WITNESS=1` under either scatter form.
An explicit `0` is refused.
Preparing the next receive during compute is opt-in with `STRIX_DIST_GPU_GAP_PREPOST=1`.
Other explicit options include
`STRIX_DIST_USB4_CALIBRATE=joint`, `STRIX_DIST_USB4_CABLE_CEILING=N` (per mille) and
`STRIX_DIST_ROUTE=auto_loaded` with `STRIX_DIST_ROUTE_LOAD`.
Both ranks set the same values. Delivered bytes are unchanged; a frame lost in any pipelined
chunk is repaired (host fixtures).
[Switch table](engine/transport/communicator.md#host-transport-integrity-single-crc-and-pipelined-chunks) · [Fixtures](../tests/dist_exchange_contract_tests.cpp).

<a id="usb4-direct-cable-options"></a>
### USB4 Direct cable scheduling options
Mixed layouts keep rank 0's name order and per-ring weighting. All-Direct keeps
latency order and equal parts. Set `STRIX_DIST_GPU_WEIGHTED=1` for per-ring weighting
on all-Direct. Two independent options are off by default on both layouts.
`STRIX_DIST_GPU_SPREAD_CABLES=1` spreads the order before the stream limit.
`STRIX_DIST_GPU_CABLE_SHARES=1` divides a cable's weight among its active rings
and enables weighting unless `STRIX_DIST_GPU_WEIGHTED=0` forces equal parts.
Set both options to `0` and unset `STRIX_DIST_GPU_WEIGHTED` to restore the layout defaults.
Both ranks agree on the policy before opening the rings. Two-rank device qualification
is pending for these options. [Setup and split rules](engine/transport/communicator.md#host-transport-integrity-single-crc-and-pipelined-chunks).

<a id="pair-exchange-adapter"></a>
### Pair exchange adapter: join wire format and late round retirement
The shared adapter ([host half](../src/xport/pair_exchange_adapter.hpp),
[device half](../src/xport/pair_exchange_adapter_hip.hpp)) resolves one wire-format switch per
engine for the TP2 joins and, for engines that record their decode rounds, one switch for late
round retirement. All three switches are off by default and unset keeps the incumbent path, its
identity and its rank fingerprint.

| Switch | Values | Scope | Class |
|---|---|---|---|
| `STRIX_GLM_XPORT_FMT` | `f32` (default), `bf16`, `i8b64`, `i4b64` | GLM decode joins on the Xfer exchange of a two-rank run | `f32` EXACT; `bf16` FAST; `i8b64`, `i4b64` TURBO |
| `STRIX_GLM_PAIR_RUN_AHEAD` | `0` (default), `1` | GLM recorded decode rounds | EXACT schedule |
| `STRIX_MINIMAX_XPORT_FMT` | `f32` (default), `bf16`, `i8b64`, `i4b64` | MiniMax prefill attention and MoE joins on the PFX route | `f32` EXACT; `bf16` FAST; `i8b64`, `i4b64` TURBO |

A packed format changes bits. It is refused under the default profile, under a baseline and below
the tier in the table, and it never degrades silently. Both ranks sum the two wire payloads in
rank order, so they hold identical state in every format. A value the format cannot carry is
counted on the device and the step is discarded with an error. The GLM route hash and the
effective configuration (`decode-wire`, `pair-run-ahead`) carry a packed format and an active
late retirement; nothing is appended at the defaults.

On GLM a packed wire runs the unfused join: the engine keeps its FP32 partial, the shared pack
kernel writes the TX slot and the shared peer-sum kernel writes the sum, followed by the separate
hyper-connection expand. `STRIX_GLM_PAIR_RUN_AHEAD=1` launches a recorded round while the previous
one is still unverified. The identity, size and CRC verdict of a round is then read during the
next round, or at the next eager exchange, instead of before the round's own tokens. It declines
with a reason when the forward graph is off (`STRIX_SERVE_PAIR_FORWARD_GRAPH=0`), on the Comm
decode exchange and with `STRIX_PAIR_STATE_DIGEST=1`.

`STRIX_MINIMAX_XPORT_FMT` selects the format that the packed prefill route already runs, so a
value has the policy, cache identity and fingerprint of the same `STRIX_TP2_EXCHANGE_FMT` value.
Setting both switches to different formats is refused.

Status: host checks and a `gfx1151` compile only. The quality gate of each packed format and
every pair timing are pending; no gain is qualified.
[GLM resolver](../src/glm/load/glm_rank_defaults.hpp) ·
[MiniMax resolver](../src/minimax/engine/mm_defaults.cpp) ·
[Host checks](../tests/xport_pair_exchange_adapter_tests.cpp).
<a id="glm-pair-idle-quiesce"></a>
### GLM pair idle receive retirement
With a live GPU-direct link, both GLM serving ranks retire queued device
receives at the first idle heartbeat. They execute the same operation after
acknowledging the heartbeat command. The heartbeat remains a 512-byte control
block. The host fixture checks startup, work and return to idle. Native
idle-and-resume qualification is pending.
[Lead](../src/glm/serve/glm_serve_lead.hpp) · [Fixture](../tests/glm_serve_cpu_tests.cpp).

<a id="ernie-ordered-fma"></a>
### Ordered host FMA dense kernel

`--ordered-simd` uses the shared CPU dense kernel. The matrix-vector
path interleaves independent outputs, and the batch vocabulary head uses
eight positions per vector. Every result keeps the scalar FMA chain.
The host selects this path when AVX2 and FMA are available.

| Engines | State |
| --- | --- |
| ERNIE 5.5 Flash Preview | Opt-in host candidate |
| Inkling2 Mini, Qwen3.8 Flash Next, Qwen3.8 27B, DeepSeek V4.1 Flash, GLM 5.3 Flash, MiniMax M3.1 Flash, Hy4 Flash, Nemotron 3.5 Bolt E4B | Unaffected |

<a id="ernie-mxfp4-table"></a>
### Table MXFP4 decode (host)

`--table-mxfp4` uses a shared host lookup for the ordinary E8M0 scale
range and delegates extreme scales to the scalar decoder. The fixture
compares signed zeros and all finite scales supported by every E2M1 code.

| Engines | State |
| --- | --- |
| ERNIE 5.5 Flash Preview | Opt-in host candidate |
| Inkling2 Mini, Qwen3.8 Flash Next, Qwen3.8 27B, DeepSeek V4.1 Flash, GLM 5.3 Flash, MiniMax M3.1 Flash, Hy4 Flash, Nemotron 3.5 Bolt E4B | Unaffected |

<a id="ernie-head-parallel-mla"></a>
### Head-parallel MLA host reference (selected-latent layer)

`--parallel-mla` partitions independent key-normalization and attention
heads. It admits decoded KV-B to the same matrix cache as other projections.

| Engines | State |
| --- | --- |
| ERNIE 5.5 Flash Preview | Opt-in host candidate |
| Inkling2 Mini, Qwen3.8 Flash Next, Qwen3.8 27B, DeepSeek V4.1 Flash, GLM 5.3 Flash, MiniMax M3.1 Flash, Hy4 Flash, Nemotron 3.5 Bolt E4B | Unaffected |

<a id="ernie-parallel-checkpoint-decode"></a>
### Parallel microscaled matrix row decoding (host)

Each FP8 or MXFP4 row uses the same decoder on the same codes and scales. The reordered decoder fixture compares FP32 bytes, including a partial FP8 tile. The host code lives in `include/strix/weight/formats/microscaled_matrix.hpp` (ERNIE binds it in `src/ernie/checkpoint.cpp`) and uses `--threads N`. Wall time is pending an official checkpoint A/B.

| Engines | State |
| --- | --- |
| ERNIE 5.5 Flash Preview | Opt-in host candidate |
| Inkling2 Mini, Qwen3.8 Flash Next, Qwen3.8 27B, DeepSeek V4.1 Flash, GLM 5.3 Flash, MiniMax M3.1 Flash, Hy4 Flash, Nemotron 3.5 Bolt E4B | Unaffected |

<a id="ernie-cpu-parallel-projections"></a>
### Row-parallel streamed CPU projections

Partitions independent output rows and keeps the input order and fused operations of each dot product. Wall time pending an official checkpoint A/B. The host code lives in `src/core/streamed_linear_reference.hpp`. The control is `--threads N`. This row applies to the ERNIE CPU candidate.

| Engines | State |
| --- | --- |
| ERNIE 5.5 Flash Preview | Opt-in host candidate |
| Inkling2 Mini, Qwen3.8 Flash Next, Qwen3.8 27B, DeepSeek V4.1 Flash, GLM 5.3 Flash, MiniMax M3.1 Flash, Hy4 Flash, Nemotron 3.5 Bolt E4B | Unaffected |

<a id="ernie-decoded-matrix-cache"></a>
### Bounded decoded matrix cache (host)

Retains immutable FP32 matrices after repeated access and evicts the least recent entries within the byte budget. Avoids rereading and decoding retained matrices. Wall time is pending an official checkpoint A/B. The host code lives in `src/core/streamed_linear_reference.hpp`. The control is `--cache-mib N`. This row applies to the ERNIE CPU candidate.

| Engines | State |
| --- | --- |
| ERNIE 5.5 Flash Preview | Opt-in host candidate |
| Inkling2 Mini, Qwen3.8 Flash Next, Qwen3.8 27B, DeepSeek V4.1 Flash, GLM 5.3 Flash, MiniMax M3.1 Flash, Hy4 Flash, Nemotron 3.5 Bolt E4B | Unaffected |

<a id="ernie-layer-major-prefill"></a>
### ERNIE layer-major CPU prefill

Keeps per-layer token order and compares all-logit bits against row-by-row prefill in the synthetic stack. Improves the locality of layer weights. Wall time pending an official checkpoint A/B. The host code lives in `src/ernie/forward.cpp`. This row applies to the ERNIE CPU candidate.

| Engines | State |
| --- | --- |
| ERNIE 5.5 Flash Preview | Opt-in host candidate |
| Inkling2 Mini, Qwen3.8 Flash Next, Qwen3.8 27B, DeepSeek V4.1 Flash, GLM 5.3 Flash, MiniMax M3.1 Flash, Hy4 Flash, Nemotron 3.5 Bolt E4B | Unaffected |

<a id="ernie-head-slabs"></a>
### Streamed CPU vocabulary head projection

Uses the same independent contiguous row dots as the whole matrix. A synthetic tail slab compares bitwise. Bounds the decoded head workspace at 64 MiB for the official shape, plus a 32 MiB input slice. The host code lives in `src/core/streamed_linear_reference.hpp`. This row applies to the ERNIE CPU candidate.

| Engines | State |
| --- | --- |
| ERNIE 5.5 Flash Preview | Opt-in host candidate |
| Inkling2 Mini, Qwen3.8 Flash Next, Qwen3.8 27B, DeepSeek V4.1 Flash, GLM 5.3 Flash, MiniMax M3.1 Flash, Hy4 Flash, Nemotron 3.5 Bolt E4B | Unaffected |


<a id="ernie-device-operator-binds"></a>
### ERNIE device operator bindings

The FP8 projections, the mHC residual sites, the head closure and the MultiMax epilogue run on shared HIP families: the dense row sweep with a row-local 128-block FP8 chunk format, the hyper-connection core, the BF16 RMS rows with a rounded-numerator Traits and a logit-hinge epilogue beside the softcap. The model supplies data only. `strix-hip-ernie-device-fixture` compares each operator with the host calls of the engine on real checkpoint tensors (FP8 weights bit for bit and sums within 5.5e-7 relative RMS; mHC bitwise; norms within 1 BF16 ulp). No engine route uses them yet, so there is no timing. The fixture lives in `tests/ernie/device_fixture_hip.hip`; the bindings are described in [the model notes](models/ernie-5.5-flash-preview/engine-bind.md#device-bindings-hip-gfx1151).

Engine matrix: inkling2-mini=unaffected, qwen3.8-flash-next=unaffected, qwen3.8-27b=unaffected, deepseek-v4.1-flash=unaffected, glm-5.3-flash=unaffected, minimax-m3.1-flash=unaffected, hy4-flash=unaffected, nemotron-3.5-bolt-e4b=unaffected

<a id="ds41-single-attention-read-ahead"></a>
### Single DeepSeek attention read-ahead

Trellis tensor-parallel attention half-sum with weight read-ahead enabled. Both calls submitted the same read-ahead; one submission remains. Removes a duplicate touch dispatch sequence. Device timing pending. The host code lives in `src/hip_deepseek41_batch_forward.hip`.

Engine matrix: inkling2-mini=unaffected, qwen3.8-flash-next=unaffected, qwen3.8-27b=unaffected, deepseek-v4.1-flash=affected, glm-5.3-flash=unaffected, minimax-m3.1-flash=unaffected, hy4-flash=unaffected, nemotron-3.5-bolt-e4b=unaffected.

<a id="ds41-cooperative-draft-staging-reuse"></a>
### DeepSeek cooperative draft staging reuse

Cooperative two-rank DSpark candidate exchange. The payload, zero padding and transfer order are preserved. Reuses two host allocations after warm-up. Device timing pending. The host code lives in `src/deepseek41/dspark/hip_deepseek41_batch_dspark.hip`.

Engine matrix: inkling2-mini=unaffected, qwen3.8-flash-next=unaffected, qwen3.8-27b=unaffected, deepseek-v4.1-flash=affected, glm-5.3-flash=unaffected, minimax-m3.1-flash=unaffected, hy4-flash=unaffected, nemotron-3.5-bolt-e4b=unaffected.

<a id="ds41-early-qb-banks"></a>
### DeepSeek row-split early query banks

Staged HIP row-split prefill can compute `q_b` chunks while the peer's final attention entries cross.
`STRIX_DS41_PREFILL_EARLY_QB` selects the number of early chunks, from 0 to 64. One is the default.
Values above one are for qualification. The runtime caps additional query banks by the local chunk count
and `STRIX_DS41_PREFILL_EARLY_QB_MIB` (1,024 MiB by default). Tasks that can park use the single-chunk rule.
The float and BF16 query forms use the same projections and RoPE in either schedule. Multi-bank identity
and timing on the current two-rank build are pending.

<a id="hip-pinned-decision-readback"></a>
### HIP pinned decision readback

`STRIX_HIP_PINNED_REPLIES=1` opts DeepSeek HIP DSpark and GLM HIP into a reusable per-engine host reply buffer. DSpark submits its token and confidence copies before one completion fence, removing one fence and two transient allocations per draft. GLM applies the same staging to checkpoint flags and selected IDs with the existing fence positions. If pinning is refused, the session uses reusable pageable storage. The default is off because live scheduling can use observed draft and decode times. Host tests compare IDs and confidence bits and count fences. Native token/state identity and timings are pending.

DeepSeek and GLM bind the HIP option. Inkling, both Qwen engines, MiniMax, Hy4 and Nemotron keep their existing routes.

### HIP completion and prefill scratch

`STRIX_HIP_COMPLETION_SPIN_US` sets the active wait budget for selected HIP reply fences in the CLI and server. The default `0` uses the incumbent blocking wait. An explicit budget from `1` to `1000` polls the recorded event or the submitted stream before falling back to the same blocking wait. Stream replies still take the native synchronization fence before the host reads them. An event reply skips that fence only when its event was created with an explicit system-scope release; events with the default, device or disabled system release also take the native event wait after a successful poll. Use a fresh process for each setting.

`STRIX_HIP_PREFILL_CSR_ARENA=1` defers the tiled A8 MoE prefill CSR reservation and its static admission to the first live block. One slab per native prefill owner is sized for its compiled tile and serves subsequent full and partial blocks on that owner's stream. Each partial row count gets its own view of the slab, with its own byte count and the same generation as the eager allocation for that row count, so full and partial bindings never share an identity. The owner retains it between requests and releases it after draining at teardown. The default `0` retains eager full-tile setup and independent partial-row allocations. The existing prefill memory admission remains conservative on both paths. Native identity and timing qualification are pending for both controls.

### Hy4.1 CUDA on-load NVFP4 dense conversion

`--profile turbo` enables conversion when the native CUDA image and device support NVFP4
(`sm_120a` on RTX PRO 6000). Set `STRIX_HY4_CUDA_NVFP4_DENSE=0` to disable it or
`=1` to require it. Reload after changing the setting.

Eligibility depends on the dense tensor encoding, independent of the expert format.
The loader converts eligible `Q8_0` and `BF16` tensors to NVFP4 in VRAM without a separate
checkpoint. Hy4.1-flash-INT4 keeps its INT4 MoE experts. On RTX PRO 6000, TURBO added
0.89 s to load time and saved 2.7–3.2 GiB of VRAM net.

On Windows WDDM the loader uses physical free VRAM from NVML when available, falling
back to `cudaMemGetInfo`. It checks space for the converted weights plus the larger of
the reserve and conversion scratch space. If memory is insufficient, the TURBO default
skips conversion. An explicit `=1` fails the load.

With converted weights, `STRIX_HY4_CUDA_TURBO_MAX_ROWS` sets the active decode
cohort limit at load time. The default `8` keeps the existing split-K workspace.
Experimental `16` doubles that reservation and extends NVFP4 to 9-16 active
requests. Larger cohorts use the original projections. This setting leaves slot
capacity and the eight-row chunk cutoff unchanged. Device qualification is pending.

<a id="hy4-engram-request-staging-reuse"></a>
### Hy4 Engram request staging reuse

Single-row Engram reads. Hash, row requests, read order and upload bytes are preserved. Reuses host vectors across layers and tokens. Device timing pending. The host code lives in `src/hy4/hip/hy4_hip_forward.hip`.

Engine matrix: inkling2-mini=unaffected, qwen3.8-flash-next=unaffected, qwen3.8-27b=unaffected, deepseek-v4.1-flash=unaffected, glm-5.3-flash=unaffected, minimax-m3.1-flash=unaffected, hy4-flash=affected, nemotron-3.5-bolt-e4b=unaffected.

<a id="glm-fixed-host-decode-metadata"></a>
### GLM fixed host decode metadata

Forward calls of at most eight rows; longer prompt calls retain dynamic staging. Token IDs, slots, positions and copy boundaries are preserved. Removes three short-forward host allocations. Device timing pending. The host code lives in `src/glm/engine/engine.hip`.

Engine matrix: inkling2-mini=unaffected, qwen3.8-flash-next=unaffected, qwen3.8-27b=unaffected, deepseek-v4.1-flash=unaffected, glm-5.3-flash=affected, minimax-m3.1-flash=unaffected, hy4-flash=unaffected, nemotron-3.5-bolt-e4b=unaffected.

<a id="gemma-target-host-descriptor-reuse"></a>
### Gemma-shaped target host descriptor reuse

Device target row verification, including mixed streams and optional KV mirrors. Populated and zero-filled descriptor slots and copy sizes are preserved. Reuses descriptor allocations after first use. Device timing pending. The host code lives in `src/gemma4/kernels/target.hip`.

Engine matrix: inkling2-mini=unaffected, qwen3.8-flash-next=unaffected, qwen3.8-27b=unaffected, deepseek-v4.1-flash=unaffected, glm-5.3-flash=unaffected, minimax-m3.1-flash=unaffected, hy4-flash=unaffected, nemotron-3.5-bolt-e4b=affected.

<a id="cpu-portable-operator-dispatch"></a>
### CPU portable operator dispatch

The optional CPU operator library selects a runtime capability level and gives each level the
complete portable A8 quantization, Q8_0 GEMV and RMSNorm table. Synthetic CPU feature descriptors
exercise the selector and compare the results bitwise with the host oracles. The selected level
currently records capabilities while all operator entries run the same portable arithmetic.
The shared code lives in `src/cpu/core/select.cpp`. The opt-in build flag is `STRIX_BACKEND_CPU`.

<a id="cohort-verification-scratch-reuse"></a>
### Cohort verification scratch reuse

Backends using the shared cohort decoder. Host cohort tests compare cohort and solo IDs, including device-draft and per-lane selection hooks. Reuses prompt planning, lane drafts, row planning, verification and commit buffers across host rounds. The steady-state counting fixture checks the full greedy IDs and committed state digest. Device wall time is unmeasured. The host code lives in `src/serve/cohort_decode.cpp`.

Engine matrix: inkling2-mini=HIP and CUDA HTTP cohorts, qwen3.8-flash-next=unaffected, qwen3.8-27b=CUDA cohort, deepseek-v4.1-flash=unaffected, glm-5.3-flash=unaffected, minimax-m3.1-flash=unaffected, hy4-flash=unaffected, nemotron-3.5-bolt-e4b=unaffected.

<a id="reference-gpu-serve-admission"></a>
### Reference GPU serve admission

The shared `strix-serve` shell explains the supported Intel family entry point and
the RMSNorm operator scope of Vulkan and Metal when those backends are requested
at the shell level. Host tests cover early refusal and the reference operator
boundary. See the [experimental backend coverage](architecture/backends.md#experimental-intel-vulkan-and-metal-backends).

Qwen guarded wave reductions can use exact DPP/permlanex16 exchanges (build-time lever, off by default: configure with `-DSTRIX_DPP_REDUCE=ON`; the all-on build uses it); addition trees are unchanged, native byte-equality qualification is pending, and no speed gain is claimed.

<a id="gemma4-exl3-shared-hadamard"></a>
## Gemma 4 shared EXL3 Hadamard

The Gemma 4 EXL3 device transform always uses `core::hadamard128` of `src/core/hadamard.hpp` with an
observer that flags each non-finite result; the rounding boundary stays at the FP16 conversion. The private copy and
its build option `STRIX_GEMMA4_EXL3_SHARED_HADAMARD` are gone: the copy ran the same butterflies in the same order,
the same scale (`hscale` rounds to `0x1.6a09e6p-4f`) and the same flags, so the arithmetic is unchanged. No speed
change is claimed. Device check: `strix-gemma4-exl3-check` and token ids equal to the previous build on one EXL3 pack.

<a id="qwen-qsa-shared-eager"></a>
## Qwen Flash Next shared eager QSA score and output

The HIP QSA launcher runs the score and value forms of `src/attn_core/eager_selected.hpp` in the CLI and
server, in every profile; the adapter supplies BF16 or int8 KV reads, captured selection counts and status checks.
The launcher's private score / output bodies were deleted after the device identity (integration head
2019eacec5, one gfx1151 node): launcher fixture PASS and 128 generated ids equal to the private form on the
automatic (MTP), eager BF16, eager KV-int8 and long-prompt (4,096) routes, and the launcher object's ISA identical
to the qualified build (no logits were compared). No gain is claimed (same ids and ISA; one sample per route within
+-1.5 %, not an ABBA timing).

| Model | Shared EXL3 Hadamard adapter | Shared eager QSA score and output |
|---|---|---|
| inkling2-mini | No Gemma 4 EXL3 adapter | No Qwen QSA adapter |
| qwen3.8-flash-next | No Gemma 4 EXL3 adapter | HIP, every profile (EXACT bind) |
| qwen3.8-27b | No Gemma 4 EXL3 adapter | Dense attention |
| deepseek-v4.1-flash | No Gemma 4 EXL3 adapter | DeepSeek sparse attention |
| glm-5.3-flash | No Gemma 4 EXL3 adapter | GLM sparse attention |
| minimax-m3.1-flash | No Gemma 4 EXL3 adapter | MiniMax sparse attention |
| hy4-flash | No Gemma 4 EXL3 adapter | Hy4 attention |
| nemotron-3.5-bolt-e4b | No Gemma 4 EXL3 adapter | Dense attention |

## Qwen product profiles

`--profile exact|fast|turbo` selects the Qwen product policy for decode,
prefill, MTP and HTTP serving. `default` remains a compatibility spelling for
the profile column selected by `exact`. `fast` applies ready and explicitly provisional
runnable levers in the [single profile table](../include/strix/qwen_profile_table.hpp).
`turbo` inherits FAST and resolves higher rows according to their declared
execution scope. The legacy `quality` column still reports its absent pack.
Where the route admits it, fast currently applies BF16 MoE route storage by exporting
`STRIX_QPF2K_MOE_ROUTE_BF16=1`, without `--allow-pending`. This bit-changing row
changes logits and is selected ahead of its qualification receipt; qualification
is in progress. Its receipt status is `provisional` and it is listed in
`profile.provisional`, with qualification stamp
`qualification in progress: moe_route_bf16`, and exactly one stderr line states
that it is bit-changing and qualification is in progress. On other routes, including
HTTP and MTP, the row stays `pending` with the same reason as an explicit request's
decline, keeps FP32 route storage and is not exported or stamped as applied. If no
provisional or unqualified row runs, the qualification stamp is `qualified`.
The FP16 recurrent chunk row (`STRIX_QPF2K_GDN_FP16_CHUNK=1`, [chunked GDN prefill](#qwen-gdn-chunk)) and the attention
budget row (`STRIX_QPF2K_QSA_BUDGET=1536`) are provisional in the same way: fast exports them without `--allow-pending`
and the stamp lists every applied provisional row (`qualification in progress: qsa_budget,moe_route_bf16,gdn_fp16_chunk`).
Single-node screen of the three rows together, plain CLI, 8K prompts: pooled KL 0.0040, top-1 agreement 97.5 %,
NLL change -0.039 on 7 held-out prompts (1,792 teacher-forced rows); prefill 8K / 32K / 128K +7.2 / +7.9 / +7.9 %.
The output head row remains pending: its builtin path continues, with one notice and its declared target in `profile.pending`.

Explicit environment variables and lever options override the profile, including
explicit off. A bit-changing explicit value other than the builtin, `off` or the admitted tier cell is an unqualified
candidate: FAST and TURBO run it only with `--allow-pending`, and EXACT (and quality) refuse it. `--allow-pending` / `STRIX_QWEN_PROFILE_ALLOW_PENDING=1` applies only
runnable genuinely pending rows for benchmarks and stamps `unqualified: <rows>`.
When combined with provisional rows, this follows the qualification-in-progress
stamp, separated by `; `. No pending row of the table is runnable today, so this flag does not change fast's resolution. The existing
`--prefill-moe-route-bf16` contract is preserved. On YaRN, profile rows refused by
rotary admission stay pending with their reason and are not exported or stamped
as applied; selection alone cannot cause that refusal. Required assets remain
mandatory, and explicit requests for unavailable code refuse. Selecting a profile
does not establish qualification. All receipts, HTTP capabilities/stats and
effective config report `profile`, `qualification`, `levers`, `pending`, `provisional`
and `unqualified` inside the `profile` object. Apply profiles at startup and restart
servers to change them.
See the [command-line contract](getting-started/engine-reference.md#command-line).

The fast path is the default in all five public engines. Use the plain recommended command and inspect its
resolution before adding overrides. `ON` means enabled; `auto` means enabled when admission guards pass;
`opt-in` requires an explicit selection. An unlisted isolated gain means unmeasured, not zero.
The [JSON catalog](optimizations.json) provides the same controls for tools; the [README](../README.md)
is the compact overview, and [toggles](toggles.md) lists every switch by area. Run commands and agent instructions are in [AGENTS.md](../AGENTS.md).

### Generic HIP device admission

The shared HIP device gate accepts an explicit `--device-profile generic-hip` on an
unambiguous AMD wave32 device. The catalogue hardware match never grants a budget or
schedule by itself. Existing qualification decisions are still scoped to their receipt.
The host fixture covers RDNA3, RDNA3.5, RDNA4, CDNA and unknown device descriptors.
[Generic HIP devices](devices.md#generic-hip-admission)

### Unmeasured device catalogue entries

The shared device catalogue provides planning identities for additional AMD, Intel and Apple GPU families.
Entries marked `unmeasured` carry no capacity or throughput estimates and confer no route qualification.
The interconnect catalogue references the shared topology classes. [Device catalogue](devices.md#catalogue)

Exactness requires fixed model content, prompt, state, profile pair and capacity. Qwen fast FP16 prefill,
dense A8, GSQ, DeepSeek trellis and GLM R1b are distinct numerical identities. Speculation verifies committed
tokens against its target from the prefill handoff state; draft changes can affect acceptance without changing
that sequence. Gains from separate campaigns must not be added. Measurements below are prior device
qualification; a host-only publication build cannot establish new device exactness or speed.

## Bounded agent prefix retention

**Engine:** `deepseek`. **Control:** `--cache-profile agent|off`. **Default:** ON,
512 MiB per rank, block 256, reserve 8192 MiB, in-run reach 0, sessions only without DSpark;
disk and before-tail OFF. Native qualification: prefix-tool resumes equal fresh prefills on both
ranks (6000 / 8192 rows, logits + state digest, 16 decoded tokens); serve, fresh process per arm,
off vs default ABBA x2 with identical text and token IDs: cold 2K miss -0.14 s mean (not slower),
an 8K prompt sharing a cached 2K prefix -3.63 s (-24 %). CPU policy, planner and
persistence-refusal contracts are tested.

Both ranks admit capture before planning/copying. Host leases cap retention at 1024 MiB per
service user/node. Explicit disk uses one shared service root: an aggregate directory quota of
max(4096 MiB, tier ceiling) (unlimited with `--prefix-cache-disk-mb 0`), 128 MiB outstanding payloads, 16384 MiB free-space floor; separate roots/users are outside
one disk quota. Target kernels and numerical identity are unchanged. Exactness means live
continuation state, fresh logits and complete IDs, with the documented digest normalization.

OFF: `--cache-profile off` supplies no fills; explicit options remain. Hard vetoes are
`--no-prefix-cache` / `--prefix-cache-mb 0`, `--no-prefix-disk`, `--no-prefix-before-tail`,
`--no-prefix-session-snapshots` and `--no-prefix-inrun-snapshots`, independent of argv order.
`STRIX_DS41_PREFIX_DIAGNOSTICS=0` disables diagnostic counters. Every qualifying exact gain
becomes default without a percentage threshold. See [controls](engine/serving/prefix-state-cache.md#deepseek-pair-agent-prefix-cache)
and [qualification](engine/serving/ds41-prefix-cache-qualification.md).

## Quality options

### SCL selective contrastive lookahead (quality option)

**Engine:** shared. **Control:** `--scl` / `STRIX_SCL`. **Default:** off.

A training-free quality option outside the tiers: on a narrow logit margin it contrasts with an intermediate layer
or scores a few drafted branches in scored verify windows that are discarded whole (keep 0). Off runs the same
programs. Bound on the Inkling 2 Mini command line; its server resolves the value and declines it.
See [SCL](optimizations/scl.md) and [adaptive depth](quality/adaptive-depth.md).

- **Evidence:** Host tests cover the trigger, contrast, lookahead plan and LoopCD. No engine binds it yet; an unbound
  engine prints a decline line. No quality or speed claim.

## Baselines, inspection and exactness

<a id="run-time-loop-depth-and-the-quality-profile"></a>
### Run-time loop depth and the quality profile

**Engine:** shared. **Control:** `--loop off|N|auto` / `STRIX_LOOP`, `--profile quality`. **Default:** off.

A model declares a `[loop]` section, and `strix/core/loop_plan.hpp` builds its layer schedule. `off` and the
native depth run the same program as before; Inkling 2 Mini keeps its trained 3 passes. `--profile quality` is a
base tier (exact or fast) plus `loop = auto`, and no model selects it by default. A launch at a non-native depth is
refused until an engine executes run-time depth. See [loop depth and the quality profile](engine/loop-and-quality.md).

### Native profile resolution through the product launchers

**Engine:** shared. **Control:** `--native-profile`. **Default:** off.

Use `strix run`, `strix serve` or `strix-serve` with `--native-profile` to use the engine's own admission and tier
selection. An explicit `--profile` reaches the engine directly. When omitted, the engine selects its usual default.
This mode also leaves KV selection to the engine. Use an asset with `--print-effective-config` to print the
engine receipt. Applicable backend, asset and placement checks still run. The engine's supported tiers and
explicit switches apply, including any provisional rows admitted by that native entry point.

- **Evidence:** Host tests cover the forwarded arguments, the native inspection path and the scoped selection of
  preset admission. This switch makes no throughput claim.

### Published tier throughput check

**Engine:** shared. **Control:** `tools/ci/check_tier_monotonicity.py`. **Default:** checked in CI.

The throughput check reads the published results by model, revision, hardware, route, prompt and phase.
It compares adjacent tiers using the median of reported repeats or separated bounds when only ranges are
available. A new decrease fails CI. See `tools/ci/tier_monotonicity_known.tsv` for the historical decreases
and remove an entry when its replacement receipt meets the tier guarantee. A decrease in this table warrants
a controlled device comparison with the same route and prompts before attributing it to a particular lever.

For integration measurements against historical rates, see the [best-on-record ledger](records/best_on_record.md)
and its [integration procedure](records/README.md).

| Engine | Master baseline | Inspect before device work | Scope / precedence |
|---|---|---|---|
| Qwen | `--baseline` / `STRIX_BASELINE=1` | `--print-effective-config` | Historical organization/arithmetic; controlled defaults suppressed, implicit context 8192; explicit tiled routes still require priced native-pool headroom |
| DeepSeek pair | `STRIX_DS41_BASELINE=1` | `--print-effective-config` | Stop production pack/draft/argv injection and switch the nine recent code defaults off unless explicitly set; older kernel defaults remain |
| DeepSeek RTX | `--baseline` / `STRIX_DS41_RTX_BASELINE=1` | `--print-config` | CLI baseline applies at its argument position; later flags win; env baseline applies before argv |
| MiniMax | `STRIX_MM_BASELINE=1` | `--print-effective-config` | All 22 resolver items use their off values; explicit environment wins; older built-in routes remain |
| GLM | `--baseline` / `STRIX_GLM_BASELINE=1` | `--print-effective-config` | R1, reference prefill, MTP loaded, comm decode exchange and per-item env off values, including seqpar/aux combine off and full scratch/query chunks; explicit overrides win; fast MoE retained for capacity |

Use a fresh process for startup-cached settings, and the same settings on both ranks where the protocol requires it.
For A/B, change one off switch at a time, first compare complete token IDs and logits/state digests, then compare
medians in interleaved runs. A baseline that changes arithmetic is a separate identity/quality comparison.
Do not add legacy opt-in flags to the default command: on Qwen they can own the explicit route and decline auto selection.

Use each engine's built-in gates now: Qwen profile-pair qualification plus operator byte checks; DeepSeek
both-rank prefill logits, greedy/verify/batch rows and transport integrity checks; RTX replica pressure,
canonical-state and plain/speculative chat gates; MiniMax golden logits, decode/verify/exchange checks;
GLM G3/G4, identity, prefill-logit and speculative-oracle gates. References must match the selected identity.
Once the bench kit lands, run `bash scripts/bench/bench.sh list`, then
`bash scripts/bench/bench.sh check --engine E --only exactness --suite quick --json` and
`bash scripts/bench/bench.sh run --engine E --only exactness --suite quick --json`.
Verdicts are `EXACT`, `MISMATCH` and `NO-REFERENCE`; the last is not a pass. The kit is not assumed present today.

### Early tiled-prefill geometry setup

**Default ON.** OFF: `STRIX_QPF2K_EARLY_SETUP=0`, `--no-early-setup`, or
config `qpf2k_early_setup = false`. CLI, config and environment restrictions combine;
`true` cannot undo another OFF. These controls preserve automatic route selection.
Eligible fresh plain CLI generation prepares immutable full-block plan validation
and prompt-independent static launcher admission before the request timer, using
a session copy and a separate static memo. Live token, position, PLE and QSA admission
still happens in the live block. MTP, HTTP, restored sessions, prefix-cache requests,
RTX state sessions and partial blocks retain their existing admission order.
This moves work out of request TTFT into startup; it does not remove work or reduce
process wall time by itself. Native local CI found 32K last-row logits bitwise
equal with early setup OFF; three-round interleaved medians were 20.09 s default
and 20.48 s OFF, a measured request-time gain. Effective config reports
`early_setup`; eligibility still determines whether the policy executes.
The capability prompt route (`STRIX_QWEN_PROMPT_CAPABILITY`, every tier including
TURBO's FP16 families) builds the same tiled owner, so it takes this setup and eager
code-object loading by default; no extra switch exists. The CLI eligibility rule is
`qpf2k::startup_first_block_decline` (include/strix/qpf2k_defaults.hpp), which names
the first condition that keeps the admission in the first block.

### Eager code-object loading

**Default ON.** OFF: `STRIX_EAGER_CODE_LOAD=0`, `--no-eager-code-load`, or config
`eager_code_load = false`. Before the first HIP runtime call the engine sets
`HIP_ENABLE_DEFERRED_LOADING=0` only when that variable is absent. Any user-supplied
value, including an empty value, wins. OFF leaves HIP's own default or user value
untouched. Inspection predicts this policy without initializing HIP or setting it.
Effective config reports `eager_code_load` and `hip_enable_deferred_loading` (null
when left to HIP). This moves first-launch code-object loading stalls out of request
time; startup grows accordingly. Native local CI found 32K last-row logits
bitwise equal with loading OFF. Three-round interleaved medians were 20.09 s
default and 20.07 s OFF, neutral within noise; no speed gain claimed.

### Automatic T16384 prefill

**Default ON at >=32,768 prompt tokens**, on the existing qualified automatic route.
`STRIX_QPF2K_T16K=0` restores the T8192-first ladder. Exact value `1` tries T16384
from 16,384 tokens; other explicit values retain the T8192 ladder. T16384 charges
workspace, metadata, native pools and mapped aliases under UMA and GTT admission.
When it does not fit, try T8192, then T4096 and T2048, preserving the fallback reason.
The tile change keeps per-output arithmetic. Native local CI found 32K last-row
logits bitwise equal with T16384 OFF. Three-round interleaved medians were
20.09 s default and 20.34 s OFF, a measured gain. T16384 at 262K and its
memory-pressure fallback remain open, nonblocking gates. Compare
full tokens, logits and committed state locally before timing. No numerical identity
tag is added. See [scratch ownership](engine/prefill/tiled-prefill.md#process-scratch-ownership).

### Exact indexer projection batching

**Default ON** for eligible ordinary prefill, with `STRIX_QPF2K_INDEX_BATCH=0` as
the OFF switch. Baseline, GSQ and `STRIX_QPF2K_DEFAULTS=0` suppress the independent
default. Explicit index rows OFF, shape and side-stream selections suppress automatic batching. Group views
are collected until their first consumer and run with the same ordered FP32 chains
and BF16 rounding; unsupported shapes use the existing exact path. This is separate
from candidate `index_proj_wmma`; disabling that numerical option keeps exact
batching. Effective config reports `index_batch`. Native local CI passed the
index-batch fixture and found 32K last-row logits bitwise equal with batching OFF.

## Bit-changing prefill options

Qwen's registry is [prefill_identity.hpp](../include/strix/prefill_identity.hpp). Each option is
**on by default once READY**, with an individual off switch and a master exact-FP16 switch.
The READY mask contains `hc_output_wmma`. The product profile resolves it ON in FAST and TURBO and OFF in EXACT (`--profile exact` runs the dense-A8 reference prefill); a run without `--profile` resolves the FAST preset (`presets.default`, as `strix run` does). EXACT is the reference and costs about +4.4 s at 32K and +66.9 s at 262K against the default (audit verification, not a new measurement). The implemented candidate `index_proj_wmma` stays outside READY and is default OFF pending qualification. The FAST and TURBO prefill identity remains
`fp16-v1+hcout16` (`prefill_identity_hash` ee2cd64684149069; where the FAST profile applies `prompt_packet` it is
`fp16-v1+hcout16+pkt-v1`, f54ceda4c6ef15c9); `--prefill-exact-fp16` gives the plain
`fp16-v1` identity (a0094634843e16ee).

| Option | What it does | Gain | Changes bits vs FP16 identity | Measured quality | Switch off (CLI / config / API / env) |
|---|---|---|---|---|---|
| `hc_output_wmma` (on in FAST and TURBO; off in EXACT) | HC output: FP16 low values and Q8 coefficients, WMMA accumulation in ascending K16 order, same sigmoid and stream mix | Passed a pre-declared confirmation held-out set | yes | `hc_output_wmma` passed a pre-declared confirmation held-out set; its NLL endpoint is measured against a rounding-equivalent control whose per-case movement is capped at +-0.02 nats/token (a bounded control allowance, not an unbiased estimate of the uncapped difference); the absolute NLL change vs the exact reference also passed (-0.37 % NLL/token, upper bound +0.38 %). The off switch restores the exact output path. | `--prefill-disable hc_output_wmma` / `prefill_disable = ["hc_output_wmma"]` / server-level only / `STRIX_PREFILL_HC_OUTPUT_WMMA=0` |
| `prompt_packet` (FAST and TURBO default where its sealed promotion `qwen-hip-prompt-packet-fast` decides the regime: gfx1151, 9,456-12,528 prompt tokens, one request; outside the band the tier below runs; EXACT and quality never apply it, and it never runs on the exact prompt arithmetic) | The prompt rows left after the T blocks, when two or more ladder units would run them, run as one partial T-owner block (one epoch; those rows take the T block's forms). Only the serial suffix below the smallest unit stays serial. Grid-aligned prompts (8K, 16K, 32K) keep the same plan | Gate v2 FAST PASS and TURBO PASS: 8 frozen plain-text windows of 9,456-12,528 tokens, 956 scored rows per class; FAST replay KL 0.00056, top-1 0.9937, dNLL -0.00044; free-running KL 0.01694, top-1 0.9587, route flip ratio 1.25; classes judged at 1.5 x null (one replay and one free null) | yes | Sealed promotion ABBA (FAST, Q4_K, one binary and pack with the gate captures): x1.144 at 9,456 and x1.079 at 12,528 tokens (noise 0.02). Earlier explicit-arm receipts at 11,664 tokens: -6.2 % (Q4_K) and -7.0 % (UD) TURBO prefill wall, -5.2 % Q4_K FAST; 0 on grid-aligned prompts | `--prefill-disable prompt_packet` / `prefill_disable = ["prompt_packet"]` / server-level only / `STRIX_PREFILL_PROMPT_PACKET=0`; `STRIX_QPF2K_SCHED` bit 256 remains an alias (refused on EXACT); `--allow-pending` runs it outside the band as an unqualified row |
| `index_proj_wmma` (off; candidate, outside READY) | BF16 indexer q/k WMMA with independent K16 panels and ordered FP32 panel addition; tag `idxproj16` | Pending local qualification | yes | Compiler, native execution, model fidelity and complete-workload gates pending | Opt in: `STRIX_PREFILL_INDEX_PROJ_WMMA=1` (TURBO incumbent; under `--profile fast` only with `--allow-pending` / `STRIX_QWEN_PROFILE_ALLOW_PENDING=1`; refused under EXACT); off: `STRIX_PREFILL_INDEX_PROJ_WMMA=0`, `--prefill-disable index_proj_wmma`, config `prefill_disable = ["index_proj_wmma"]`; master exact switch also disables |
| `index_score_wmma` (off; candidate, outside READY) | FAST prefill BF16 query/pool dot products, independent K16 panels with FP32 addition, per-head ReLU, unchanged selector; tag `idxscore16` | Pending local qualification | yes | Compiler, native execution, model fidelity and complete-workload gates pending; [fixture contract](engine/prefill/index-score-wmma.md) | Opt in: `STRIX_PREFILL_INDEX_SCORE_WMMA=1` (TURBO incumbent; under `--profile fast` only with `--allow-pending`); tall BF16 pooled `=2` only with `--allow-pending` / `STRIX_QWEN_PROFILE_ALLOW_PENDING=1` in FAST and TURBO; refused under EXACT; off: `STRIX_PREFILL_INDEX_SCORE_WMMA=0`, `--prefill-disable index_score_wmma`, config `prefill_disable = ["index_score_wmma"]`; master exact switch also disables |

The prefill identity hash is FNV-1a 64 of the identity name. The enabled-set tag is not
executed-path evidence: OUT16 requires the fast HC component, the qualified wide shape
(hidden 2560, four streams, rank 320), QPF2K HC admission, FP32 normalized rows and
compatible output selection. Serial suffixes, incompatible normalization forms and
non-fast profiles can retain `hcout16` without executing OUT16. The once-per-process
stderr witness does not establish execution for every request.

Candidate admission: an explicit value of a candidate (any option outside READY) runs only when the
requested tier's column of its profile row admits that value (ready or provisional: FAST `gdn_fp16_chunk=1`, the
TURBO index and PLE incumbents). Every other value (C32 rev 3, C64, tall pooled scores, FAST index projections and
scores, PLE and gate rows outside TURBO, TR=8 attend) needs `--allow-pending` / `STRIX_QWEN_PROFILE_ALLOW_PENDING=1`,
on the CLI and the HTTP server alike, and EXACT refuses every bit-changing value. The same shared check covers every
explicit switch of the [profile table](../include/strix/qwen_profile_table.hpp) and the final `--numerical-profile` /
`--prefill-numerical-profile` recipe: EXACT admits `exact-v5`, and the dense-A8 recipe only on the routes that run it
as their reference (automatic tiled prompt route, MTP windows, known-prefix full-row windows; refused on plain serial
decode). The QSA union cap draft (`STRIX_QPF2K_QSA_UNION_CAP=N`, N > 0) has a profile row of its own: EXACT refuses it
and FAST / TURBO run it only with `--allow-pending`; 0 keeps the exact selection. The capped union ranks the indexer
scores of its score-ring slice, so it is launched once per slice; the call keeps the uncapped schedule's single attend
launch over all its groups (`STRIX_QSA_FAST_STATS=1` reports `batch_unions` and `batch_launches`).

Use `--prefill-exact-fp16`, `prefill_exact_fp16 = true`, or `STRIX_PREFILL_EXACT_FP16=1`
to switch all arithmetic options in this registry off. `--prefill-disable` accepts comma-separated names and can be repeated;
unknown or empty names are rejected. CLI/config restrictions combine with environment restrictions;
a config `false` or empty array does not re-enable an environment-disabled option.
These arithmetic controls preserve automatic route selection.

The decode-token app and its `--http-serve` mode share these startup controls.
`--config FILE` reads the arithmetic keys above and the exact startup booleans `qpf2k_early_setup` and `eager_code_load` as `key = value` assignments,
one per line, with lowercase booleans, single-line arrays of double-quoted names and `#` comments.
Unknown/duplicate keys and malformed values are rejected. For example:

```text
prefill_exact_fp16 = false
prefill_disable = ["hc_output_wmma"]
```

Receipts, `--print-effective-config`, HTTP response `strix` receipts and `GET /v1/capabilities`
report `prefill_identity`, `prefill_identity_hash` (16 lowercase hex digits), and
`prefill_options_active` (names in registry order). This identifies the option set; the existing
numerical profile pair still identifies the surrounding arithmetic. Every changed active set
must be re-qualified against its own reference. The set is declared on every route, but
`hc_output_wmma` executes only when prefill runs a fast prefill profile (stderr witness
`qpf2k HC out16 active`); on other routes, including `--baseline` and explicit dense-A8 routes,
it is inert. Equivalence never uses the declared set alone: prefix-state cache keys include the
effective prefill command line (both numerical profiles and `--baseline`), and session state
carries the compiled prefill execution identity, so routes with different arithmetic never compare equal.

Product profiles remain independent of this registry. In particular, `--profile fast`
can select provisional BF16 MoE route storage even with `--prefill-exact-fp16`;
use `--prefill-moe-route-bf16 off` to restore FP32 route storage too. The storage
descriptor and component bit remain in the profile-pair identity, which is composed
with the governed option mask/hash for compiled prefill and cache compatibility.

**Server-level only:** restart the server to change these options. Compiled prefill plans and
prefix-state caches are shared across requests; the enabled set is bound into compiled execution,
lineage and persistent-cache keys. The process-wide override has no request-scoped synchronization.
A per-call getter alone cannot isolate concurrent or resumed requests. Request fields `prefill_exact_fp16` and `prefill_disable` are refused with HTTP 400.

## Qwen

```sh
strix-hip-decode-token MODEL.gguf $(cat prompt.ids) --generate 256
```

Add `--print-effective-config` to inspect effective argv, environment/provenance, budgets and profile pair,
then exit before HIP initialization. See [command-line admission](getting-started/engine-reference.md#command-line).
The historical baseline resolves ordinary generation with exact-v5, prepared execution, shared overlap,
GDN islands and implicit context 8192; it does not automatically select dense A8 or enlarge the context.

### Certified prefix restart and in-flight joining

**Engine:** `qwen`. **Default:** disk persistence/durability on when an explicit
prefix directory is configured; joining on wherever the cache is on, acting only on
concurrent strict L0 certified batch routes (inert on the single runner).
Automatic HTTP budgets and batch L1 qualification remain off.

- **Contract:** reuse the existing v1 store, execution signature, full-T certificates
  and cold continuation. Joining requires solo groups and compatible suffix units;
  it never changes the T/tail block plan. Invalid, cancelled or unavailable producers
  fall back to lookup/cold execution. Native gate on the strict L0 batch route:
  9/9 mixed-arrival joining runs and a disk restart bitwise identical to cold;
  joiner TTFT -40 %, aggregate throughput +65 %.
- **Off switches:** `--prefix-cache-inflight off` / `STRIX_PREFIX_CACHE_INFLIGHT=0`,
  `--prefix-cache-disk off` / `STRIX_PREFIX_CACHE_DISK=0`, and
  `--prefix-cache-durable off` / `STRIX_PREFIX_CACHE_DURABLE=0`; CLI wins. Master
  cache off disables all reuse; baseline preserves the legacy cache behavior.
- **Inspect/gate:** `prefix_cache` in effective config and HTTP capabilities reports
  guarded policy. See [guards and disk contract](engine/serving/prefix-state-cache.md#certified-restart-and-in-flight-joining)
  and [mixed-arrival/restart gate](engine/serving/serving.md#prefix-joining-and-restart-qualification).

<a id="qwen-tiled"></a>

### Automatic tiled prefill, expert union and router rows

**Engine:** `qwen`. **Control:** `--known-prefix-window; --known-prefix-full-rows; --known-prefix-prefill-rows; --known-prefix-expert-union; --known-window-router-rows; --prefill-numerical-profile`. **Default:** auto.

The plain generation command resolves to the measured production organization with dense-A8 decode. Its prefill arithmetic follows the tier: `--profile fast` and `--profile turbo` run `fast-prefill-f16wmma-v1` (with `hc_output_wmma`), `--profile exact` runs the dense-A8 reference prefill with `hc_output_wmma` off; no `--profile` resolves the FAST preset (`presets.default`, as `strix run` does). EXACT is the reference and costs about +4.4 s at 32K and +66.9 s at 262K against the default (audit verification, not a new measurement).

- **Preconditions:** Pinned verified checkpoint, qualified gfx1151 target, A8 runtime, >=16 prompt tokens, positive generation, eligible eager registered mapping, unambiguous UMA/GTT observations and sufficient backing capacity.
- **Automatic selection:** Largest prompt-fitting T in 16384/8192/4096/2048/1024/256/64/16; automatic T16384 starts at 32,768 prompt tokens. Context rounds prompt + max(generation,512) up to 512, minimum 8192, clamped to the model maximum (262,144); T falls back from T16384 (when eligible) through 8192 -> 4096 -> 2048 before declining (insufficient-memory when no tile fits the budget; prompt-exceeds-model-context above the maximum); --unqualified-context is automatic above 8192. Explicit context is preserved. Full budgets: 8 GiB workspace / 1 GiB metadata / 120 GiB UMA / 4 GiB headroom, scaled down with available memory (headroom starts at at least 1 GiB). Native pools are priced at every T under UMA/GTT limits and can raise required headroom or lower the admitted tile. Under this pricing, 131,072 and 262,143 real-text tokens admit automatic T16384, and T8192 as before with `STRIX_QPF2K_T16K=0`, with no fallback. Routed expert union and router rows are on. Tail owners follow the admitted ladder.
- **Fallback notice:** One admitted line reports T/context. Refusal prints `Qwen auto-prefill declined: <reason>; using serial prefill`. Explicit MTP/cohorts, serving prefix files, lookup, known-prefix/low-level flags and target-input export retain their explicit route without this notice. The diagnostic/execution-control variables STRIX_PREFILL_LOGITS_DIGEST, STRIX_RTX_EXPORT_STATE, STRIX_QRTX_STEP_DUMP and STRIX_PROMPT_BATCH_ROWS (non-empty, not 0) decline with the line above and fall back to the historical resolution, including its 8192-token default context: a longer prompt is then refused before any work (pass an explicit --context for a slow serial run). GSQ declines the new auto route. MTP decode and the HTTP server do not get fast prefill automatically yet. FP16 operand/plan refusal can retain dense-A8 tiling with an arithmetic-fallback reason. HTTP serving resolves its own automatic T8192 ([HTTP serving prefill](#qwen-serve-prefill)).
- **Exactness evidence:** Tokens and terminal FP32 logits digests match the reference for the selected profile pair, including 32K/64K/128K/262K. Fast FP16 prefill is exact relative to its own reference, not bit-identical to dense-A8 serial prefill; longer-context fidelity remains outside the 8192 qualification.
- **Off switch:** --baseline / STRIX_BASELINE=1 restores historical resolution; STRIX_PREFILL_F16=0 or --known-prefix-window=0 declines automatic tiling. --prefill-numerical-profile dense-a8 retains tiling with dense-A8 arithmetic. Controlled feature =0 or STRIX_QPF2K_DEFAULTS=0 also declines auto selection; exact operator A/B needs an explicit route with the same profile pair.
- **Measured gain:** One Strix Halo node, public main 85353311b: 32K 19.13 s = 1,713 tok/s; 131,072 tokens 81.08 s = 1,617 tok/s; 262,143 tokens 173.74 s = 1,509 tok/s. Previous documented default externally reported about 119 tok/s versus about 822 with union + router rows; separate from local measurements.
- **Implementation / evidence:** [Resolver](../apps/qwen_effective_config.hpp), [profiles](engine/prefill/prefill-numerical-profile.md), [results](performance.md#qwen-prefill-and-defaults)

<a id="qwen-serve-prefill"></a>

### HTTP serving prefill: automatic T8192 and 1024-row cache checkpoints

**Engine:** `qwen`. **Control:** `--known-prefix-prefill-rows; STRIX_SERVE_PREFILL; --prefix-cache-block-rows`. **Default:** ON.

HTTP serving (`--http-serve`) without an explicit tiled configuration resolves the tiled known-prefix route at T8192, with the same arithmetic as an explicit T. A configured prefix cache uses 1024-row checkpoints when 1024 divides T. Tail-size prompt units (`STRIX_BATCH_PROMPT_SMALL=1`) stay opt-in.

- **Preconditions:** Qualified native Qwen checkpoint/target, MTP assets and calibration contract, row-count-independent arithmetic, native rotary, eager execution, registered (not copied) target residency. Startup admits T only if compiled arenas, metadata, committed model backing, native primary/tail prefill owners, staging reserve and one runnable MTP slot fit observed host/GTT memory and headroom; otherwise it tries T4096 down to T16 and prints `Qwen serve-prefill: ...` with each rejection reason. `--print-effective-config` runs the same admission.
- **Exactness evidence:** Batch service gate (service off / cancel-only / on, nested admission on / off) and HTTP slots gate (1/2/4/8 clients) EXACT against a sequential explicit-T2048 reference: complete token IDs and committed target state (service/nesting also prompt state). The gates do not compare logits.
- **Off switch:** `STRIX_SERVE_PREFILL=0` with an explicit tiled configuration; `--prefix-cache-block-rows 0` (T-sized checkpoints). Explicit `--known-prefix-prefill-rows` and budgets always win; `--baseline` / `STRIX_BASELINE=1` suppresses the automatic T.
- **Measured gain:** One Strix Halo node, same binary, interleaved arms, identical token IDs, versus explicit T2048: cold TTFT 21.95 vs 22.93 s at 17K tokens (-4.3 %), 11.08/11.11 vs 11.53/11.58 s for two 8.5K prompts (-3.9 %/-4.0 %); eight staggered 8.5K prompts queued: TTFT p50 65.3 vs 66.4-71.7 s, wave wall 103.7 vs 105.2-110.2 s. T8192 uses capacity: 29 vs 55 admitted slots, a queueing tradeoff only above 29 concurrent requests.
- **Implementation / evidence:** [Resolver](../apps/qwen_effective_config.hpp), [serving](engine/serving/serving.md#default-prompt-prefill)

<a id="qwen-http-slot-admission"></a>

### Qwen HTTP slot growth at cohort admission

**Engine:** Qwen Flash Next HIP HTTP cohort. **Control:** `--http-slot-build admission`. **Default:** `--http-slot-build on-demand`.

When queued work needs more slots, the scheduler keeps stepping the active cohort and prepares additional slots before admitting the next cohort. The allocator enters its device-wide setup phase with zero live lanes. The same capacity ceiling and per-slot memory checks apply. An admission can wait for the current cohort to drain.

- **Exactness evidence:** The host replay checks the full IDs and final state digests for active and queued requests, including declined growth. Native identity and timing are pending.
- **Measured gain:** Pending. The HTTP slots gate compares the largest active-stream token gap and next-cohort TTFT with staggered arrivals.
- **Implementation / evidence:** [Slot policy](../include/strix/serve/slot_capacity.hpp), [serving](engine/serving/serving.md), [gate](../tests/http_slots_gpu_gate.py).

<a id="qwen-residency"></a>

### UMA registered residency

**Engine:** `qwen`. **Control:** `--residency register`. **Default:** ON.

Register the mmap-backed GGUF without a second full model allocation.

- **Preconditions:** UMA GPU, mappable GGUF and capacity for model/state/workspaces.
- **Automatic selection:** CLI default on UMA.
- **Fallback notice:** Registration/setup failure is an error; there is no silent full-copy conversion.
- **Exactness evidence:** Weight bytes are unchanged; compare same-profile tokens and state/logit digests.
- **Off switch:** --residency copy (requires capacity for the copy)
- **Measured gain:** No isolated measurement
- **Implementation / evidence:** [Residency](operations/model-weight-residency.md)

### Registered page lock

**Engine:** `qwen`. **Control:** `STRIX_MODEL_REGISTER_MLOCK`. **Default:** ON when `RLIMIT_MEMLOCK` covers the registered bytes.

Keep registered model pages off the reclaim LRU so host memory pressure cannot evict the process's GPU queues.

- **Preconditions:** Linux, `--residency register`, `RLIMIT_MEMLOCK` >= registered bytes.
- **Automatic selection:** Every registered model mapping; HTTP slot sizing subtracts any registered bytes that stay unlocked from `MemAvailable`.
- **Fallback notice:** `model residency: RLIMIT_MEMLOCK below ...` or `mlock of ... failed`; the pages stay unlocked.
- **Exactness evidence:** Weight bytes, kernels and arithmetic are unchanged; only page residency and the slot-capacity estimate change.
- **Off switch:** STRIX_MODEL_REGISTER_MLOCK=0
- **Measured gain:** One Strix Halo node, HTTP server: cold starts locked 42/42 vs unlocked 5 hangs in 41 (GPU queues evicted, never restored); 8 x 8500-token clients 106.1 vs 106.8 s (1.55 vs 1.5 tok/s, ABBA); 16 clients complete (320/320 tokens, 187-199 s) where the unlocked server stalled during on-demand slot growth in both legs. Automatic slots reflect the real headroom (29 -> 8 on the measured node).
- **Implementation / evidence:** [Residency](operations/model-weight-residency.md#registered-page-lock)

### Registration prefault

**Engine:** every HIP engine that registers a mapped model file (`qwen` GGUF, dense packs, MTP sidecar). **Control:** `STRIX_MODEL_PREFAULT`. **Default:** ON.

Before the registered ranges of a mapped model are pinned, the same ranges are read into the page cache from up to 16 threads (64 MiB chunks). Without it the driver faults every page in from the registering thread, which on a cold page cache reads the file through one thread.

- **Preconditions:** Linux, `--residency register` (registered file mapping).
- **Exactness evidence:** Page residency only: the populate reads the file and writes nothing. Same registered bytes and tensor storages; Qwen MoE greedy ids equal ON vs OFF (64-token prompt, 32 tokens, cold cache).
- **Off switch:** STRIX_MODEL_PREFAULT=0
- **Measured gain:** One Strix Halo node, Qwen MoE UD-Q4_K_XL GGUF (82.5 GB registered), same binary ON vs OFF: cold page cache, load-only 21.9 vs 36.6 s; engine registration done at 21.4 vs 35.9 s, first token 84.9 vs 98.5 s; warm page cache 1.37 / 1.38 vs 1.99 / 2.00 s (ABAB). Peak RSS and bytes read unchanged.
- **Implementation / evidence:** `src/hip_model_residency.cpp` (`create_impl`), `MappedModelFile::prefault_parallel`

### Resident copy registered source

**Engine:** every HIP engine that copies a mapped model into device memory (`--residency copy`, `--mtp-sidecar-residency copy`). **Control:** `STRIX_MODEL_COPY_REGISTERED`. **Default:** automatic (ON on HIP runtimes from 7.17 on integrated GPUs, OFF elsewhere).

HIP 7.17 copies pageable host memory to an integrated GPU through a CPU staging buffer, so a resident copy straight from the read-only model mapping fell to 24-27 GB/s (74-79 GB/s on HIP 7.16). On those runtimes the copy now registers each 256 MiB piece of its range (the piece rule of the registered path, `STRIX_MODEL_REGISTER_CHUNK_BYTES`), copies it and releases the registration at once; nothing of the model stays registered after setup. On HIP 7.16 and on discrete GPUs the direct copy stays (on 7.16 it is the faster form).

- **Preconditions:** `--residency copy` or a copied MTP sidecar; the rule reads the HIP runtime version and the device's integrated attribute.
- **Exactness evidence:** Same bytes at the same device addresses (byte comparison of every arm in the transfer bench; same `copied_bytes`). A piece the runtime refuses to register is copied directly.
- **Off switch:** STRIX_MODEL_COPY_REGISTERED=0 (1 forces it everywhere)
- **Measured gain:** One Strix Halo node (gfx1151), page-cache-warm GGUF, 3 GiB regions read for the first time: direct 24-27 GB/s on HIP 7.17 vs registered 50-57 GB/s (both runtimes); HIP 7.16 direct 74-79 GB/s. Whole resident copy of Qwen3-0.6B Q8_0 (0.80 GB): HIP 7.17 46 / 46 ms registered vs 57 / 57 ms direct; HIP 7.16 the rule keeps direct, 36 / 36 ms vs 47-48 ms forced registered (ABAB, same binary per runtime).
- **Implementation / evidence:** `src/hip_model_residency.cpp` (`copy_through_registered_source`), rule and piece plan `include/strix/residency/copy_source.hpp`, test `tests/model_copy_source_tests.cpp`

### Qwen dense HIP shared weight load

**Engine:** `qwen` (dense 27B HIP engine: `strix-hip-qwen35-decode`, `-spec`, `-pair`). **Control:** `STRIX_LOAD_WORKERS`, `STRIX_LOAD_STAGING_MIB` (the shared loader's knobs). **Default:** ON.

The dense engine's own loader read each tensor with one buffered stream into a 64 MiB pageable buffer and copied it with a synchronous `hipMemcpy`, so reading and copying alternated on one thread and the whole file stayed in the page cache. Its tensors now queue on the shared range loader (`core::HipRangeWeightLoader`, the one DeepSeek, MiniMax and Hy4 use): parallel unbuffered reads into pinned staging, uploads overlapped with the reads, one wait before the first use (trunk and MTP layer).

- **Preconditions:** a file system that accepts O_DIRECT (else buffered reads through the same queue).
- **Exactness evidence:** Same tensor bytes at the same device buffers; 8 greedy ids identical over 6 runs (old and new loader, cold and warm).
- **Off switch:** none (the private loader is removed); `STRIX_LOAD_WORKERS=1` serialises the reads.
- **Measured gain:** One Strix Halo node, Qwen3.8-27B IU4 GGUF (13.96 GiB of weights), page cache dropped: load 9.4 / 9.3 s -> 2.6 / 2.5 s (5.8 GiB/s); page cache warm: 3.3 -> 2.5 s. The file no longer stays in the page cache after the load (+14.4 GB of cache before).
- **Implementation / evidence:** `src/qwen35/hip/engine.hip` (`Loader`), shared `src/core/hip_range_weight_loader.hpp`

### Serving PLE table re-warm

**Engine:** `qwen`. **Control:** `STRIX_PLE_REWARM`. **Default:** ON (bounded).

Populate the file-backed PLE n-gram table once more right before the HTTP server listens, because the slot allocations after the startup warm reclaim part of it.

- **Preconditions:** HTTP serving, startup warm on (`STRIX_PLE_WARM`), no PLE reclaim or copy-all mode, every registered model byte locked, `MemAvailable` above 4 GiB. When the missing table pages do not all fit, missing 64 MiB chunks are populated up to `MemAvailable` - 4 GiB (`STRIX_PLE_REWARM=full`: all or nothing). The walk stops at the first chunk whose missing bytes would exceed the remaining budget, so at least 4 GiB stays available.
- **Automatic selection:** Every HTTP server start that meets the preconditions; never forces page touching.
- **Fallback notice:** `file-backed tensors: re-warmed X of Y GB not resident (capped ...)` or `re-warm skipped (<reason>; N GB not resident)`.
- **Exactness evidence:** Page residency only; token ids and prompt/final committed-state digests equal ON vs OFF.
- **Off switch:** STRIX_PLE_REWARM=0
- **Measured gain:** With headroom, the first 8000-token request's PLE gather 7 ms vs 0.6-1.3 s cold. On a node whose slots fill memory (8 slots, 17-22 GB of the table not resident) the capped re-warm fills 10-13 GB in 5-6 s before listening: first 8000-token PLE gather 0.98 vs 1.56 s, prefill 14.20 vs 14.68 s (first request) and 12.16 vs 12.43 s (second), ABBA, identical token ids and state digests. `STRIX_PLE_SERVE_RESERVE=1` (opt-in) keeps the table out of slot sizing and serve-prefill admission instead; on that node it costs T8192 (T4096) and slots (8 -> 3).
- **Implementation / evidence:** `apps/hip_decode_token_main.cpp` (re-warm guard), `apps/qwen_effective_config.hpp` (reservation)

### Prompt-group PLE gather staging

**Engine:** `qwen`. **Control:** `STRIX_PLE_PREPARED_ROWS_SERVE`. **Default:** ON.

In a prompt group, gather the next segment's PLE rows on a stage thread into the other staging slot while the current segment gathers inline.

- **Preconditions:** HTTP prompt groups on the plain file-mapped PLE route (not reclaim/rolling modes, not verify windows).
- **Automatic selection:** Every multi-segment prompt group.
- **Fallback notice:** None; a stage that does not match position, every row id and the table source is discarded and the rows are gathered inline.
- **Exactness evidence:** Token ids and prompt/final committed-state digests equal ON vs OFF (solo 8K and 8x1024 groups).
- **Off switch:** STRIX_PLE_PREPARED_ROWS_SERVE=0
- **Measured gain:** Inline PLE gather of a cold first 8x1024 group 183 vs 403 ms. 8x1024 makespan in two paired legs: 25.30 vs 25.19 s (within noise). Warm per-segment gathers are 10-50 ms, so the ceiling is about 1 % of a group.
- **Implementation / evidence:** `src/hip_ple_launcher.hip` (`stage_serve`), `include/strix/ple_staged_gather.hpp`

### Prompt-group size by load

**Engine:** `qwen`. **Control:** `STRIX_PROMPT_BATCH_AUTO`, `STRIX_PROMPT_BATCH_AUTO_QUEUE`. **Default:** ON (threshold 1).

An HTTP prompt group takes at most 4 blocks, so the first prompts of a burst finish sooner, unless every slot is busy and at least `STRIX_PROMPT_BATCH_AUTO_QUEUE` requests wait for one; then it fills the row budget as before.

- **Preconditions:** HTTP batched server with prompt grouping on; no explicit `STRIX_PROMPT_BATCH_ROWS`.
- **Automatic selection:** Every prompt group; the cap follows the slot and queue state when the group forms (`STRIX_PROMPT_BATCH_LOG=1` ends each group line in `idle cap 4` or `backlog`).
- **Fallback notice:** None; scheduling only.
- **Exactness evidence:** Token ids equal on vs off in every request of all 48 paired bursts (each block runs the same arithmetic in any group).
- **Off switch:** STRIX_PROMPT_BATCH_AUTO=0
- **Measured gain:** One Strix Halo node, 8 slots, 4 output tokens, 24 paired bursts per cell (fresh server per arm, order alternating over six turns), on vs STRIX_PROMPT_BATCH_AUTO=0. 8 x 1024 burst: first-token p50 8.62 vs 10.25 s (-21 %), mean completion 9.19 vs 11.22 s (-23 %), makespan +1.2 % (95 % CI -1.3 to +6.0 %, not resolved). 16 x 1024 burst (8 queued): first-token p50 12.63 vs 14.58 s (-15 %), mean completion 14.52 vs 15.51 s (-7.7 %), makespan +0.2 % (95 % CI -1.5 to +1.8 %). Threshold sweep (one turn): 3 or 9 queued requests did not shorten 10/12/16 x 1024 bursts, so the default is 1.
- **Implementation / evidence:** `apps/hip_mtp_decode_bridge.hpp` (`run_prompt_group`), `apps/hip_http_serve.hpp` (queued-request hint)

<a id="qwen-l1"></a>

### PLE page reclaim and prefetch admission

**Engine:** `qwen`. **Control:** `STRIX_PLE_RECLAIMABLE=auto`. **Default:** auto.

Reclaim file-backed L1 PLE pages and gather immutable rows through bounded owned O_DIRECT buffers.

- **Preconditions:** Linux, nonempty plain CLI prompt, tiled known prefill, registered file mapping, no model copies or graph promotion, no cohort/serving/planned PLE IO. The MTP CLI extension requires one eager tiled request, R2/R4/R8 verifier owners (including adaptive row sets and min-p speculation), and no wide-copy verifier, depth/survival controller, golden dump, metadata-only diagnostic, recording or sampled timing schedule. Exactly one file-backed IQ4_NL/BF16 n-gram table, valid extents and unregistered interior pages, valid prompt hashes, and a verified page drop within the existing residual bound.
- **Automatic selection:** Auto tries verified page-drop admission. Rolling opens the actual mapped inode a second time with O_DIRECT and probes aligned reads before setup drop or credit. Raw Linux io_uring syscalls use a 512-request queue and a dedicated submission/completion thread, without liburing. Sorted, deduplicated 4 KiB pages coalesce into runs of at most 128 KiB. Unsupported setup/opcode detection (ENOSYS, EPERM or EINVAL) retains the checked O_DIRECT descriptor and selects the existing 32-thread pread pool; the activation witness names the backend and fallback errno. Short aligned completions continue, EINTR/EAGAIN retry within a fixed limit, and other errors invalidate source credit after draining I/O. The setup helper submits the next GPU block first and waits for its complete read wave before issuing later-block lookahead. Small caps split that wave in position order. Queued shared runs are promoted on critical demand, and lookahead dispatch pauses while a critical request remains pending, including beyond device queue depth. Rows, including page straddles, are copied exclusively from an owned aligned arena; the rolling reader has no model-mapping pointer. The primary plain-CLI prefill owner starts block-0 staging during runtime setup, overlapping the already active bounded direct-read lookahead and subsequent setup. A single claim prevents tail owners from duplicating that prime. The c1 worker starts the next GPU block's copy before the current block's PLE GPU launches, using the idle staging slot in H=1024 source chunks, while lookahead targets two GPU blocks ahead. Each completed source chunk supplies an immutable pinned page-to-buffer view to the joined copy workers; these helpers avoid per-row ledger/cache locks while using the same row conversion and destination offsets. Plain rolling hashes independent position ranges in parallel with the same preceding token history and EOS rules. Decode retains its existing source leases and lookup paths. Plain CLI reservations protect current, future and in-flight pages; consumed pages remain cached until capacity pressure requires replacement. Smaller caps split source windows and shrink or throttle lookahead. Both plain CLI and MTP decode use a fixed replaceable 256 MiB source LRU by default, independent of generation length. MTP retains explicit turn/epoch bindings, calibration draining and fresh repeated-sample turns. After calibration drains, its prompt phase starts the same critical-first capped lookahead pipeline; preflight primes block-0 staging and c1 fills the next block at the original offsets. Joined helpers validate immutable source views against the turn, phase, mapping and file offset. Tail-owner copies share one source permit, and phase changes/cancellation drain registered staging tasks before retiring prompt pages. The prompt pipeline retires before adaptive decode reuses the source arena. Adaptive R2/R4/R8 verify gathers lease their complete physical row horizon, including min-p padding, against the same fixed decode quota until CPU staging completes. Serial fallback and rejection replay retain or re-fetch identical owned rows; speculative absolute positions never advance the prompt cursor. Min-p may select owners using measured costs: enabling residency does not freeze that schedule or establish native token/logit/state equality. The predictor receives no PLE credit. Source failures invalidate credit, and cleanup drains readers and I/O. After the one-time setup drop, rolling performs no madvise, fadvise or mincore during source gathers or decode. One table-wide mincore observes the mapping at each drained request end (and final retirement); shared boundary pages and the setup residual may remain. HTTP, cohorts, graph, copied-model, cache restore and planned-I/O routes retain their exclusions. Mapper-protected PLE interiors retain the previous plain prompt-wide path. Defaulted auto remains suppressed for GSQ owners and STRIX_QPF2K_DEFAULTS=0.
- **MTP admission and status:** Inspection predicts the envelope but always reports verified credit as zero. Runtime credit is available only after setup drop/mincore verification and is subtracted once from model backing. Plain and MTP prefill share one reservation function: verified credit already includes the cap, decode quota and margin, which are never added again. Reader/turn metadata stays separately charged. Sidecar setup has retired before this check; only its retained cap remains. The MTP window charge is bounded by its shared arena cap plus four capture caps per configured owner and the checkpoint cap only when full rollback allocates it, also bounded by the native combined total cap. Golden/replay caps are setup payload. All native limits stay enforced, with conservative total/incremental/GTT checks and a 4 GiB physical margin. Credit never augments MemAvailable or remaining GTT. Automatic MTP setup failure refuses before warming because a zero-credit fallback envelope has not been admitted. CPU source-byte/lifecycle tests do not qualify native MTP tokens, terminal logits or canonical state; GPU ON/OFF qualification remains required. No extended-context or serving qualification follows from this memory policy.
- **Paged resident serving** `STRIX_PLE_RECLAIMABLE=1` on native eager HTTP admits the `STRIX_PLE_PAGED` file-mapped route. Shared staging gathers the needed table rows. `--ple-max-inflight-ios` explicitly caps its readers from 1 to 64 and can carry the result of a site-specific I/O sweep. With no override, paged PLE retains the automatic reader limit. The planned pread backend retains its separate default of four.
- **Rolling controls:** `STRIX_PLE_ROLLING=0` or `STRIX_CTX_EXACT_MEMORY=0` restores the previous prompt-wide mmap planner, credit and staging path on plain CLI, and whole-table warm residency with zero credit on MTP. Both switches ignore rolling tuning. `STRIX_PLE_ROLLING_POSITIONS` accepts powers of two from 256 through 65536. `STRIX_PLE_ROLLING_CAP_BYTES` selects the owned prefill cap for both rolling routes; the default is 3221225472 bytes. It must be page aligned and hold two worst-case positions; MTP additionally requires space for its H-sized wave. The aligned arena reserves cap plus decode allowance as process memory. Admission and inspection use the same cap plus decode plus 64 MiB plus cap/64 formula; metadata has a separate conservative owner reservation (512 bytes per possible arena page plus 2 MiB for reader/ledger/queue metadata, in addition to prompt IDs and turn metadata). File-cache contribution of direct source reads is zero. `STRIX_PLE_ROLLING_STATS=1` reports reads issued, bytes read, cache hits, background/demand read-wait time, owned arena and used-page peaks, and end-of-request mapping resident pages. Plain rolling also emits one stderr line per consumed block with its block index, first position, rows, bytes-read, read-wait-ms, copy-ms, hash-ms and join-wait-ms, plus critical-bytes, critical-read-ms, critical-iops, critical-MB-s and lookahead-bytes. Critical bytes and operations count newly issued reads assigned to source windows overlapping the consumed block, including setup and independent lookahead reads that prepared it. Critical read time spans their first submission through last completion; IOPS includes retry/short-read completions and MB/s uses decimal megabytes. These are application I/O rates, not device counters. Shared completed cache hits contribute zero new bytes. Lookahead bytes count completed read waves assigned beyond this block at the observation. Cap-split waves retain their original source-window attribution; overlapping partial launches can therefore include the same wave and must not be summed as independent I/O. Bytes count new reads assigned to that block's staging/demand issuer (including its setup prime); shared pending reads are counted only by their issuer, and independent lookahead remains in the summary. Read wait is caller time joining owned-page completion, copy is joined conversion/copy wall time, hash includes launcher validation, and join wait is exposed launch-thread time. Copy/read times may be hidden by setup or GPU work and must not be added to join wait. All block fields are STATS-only and never enter stdout or numerical digests. Existing gather hidden/exposed time, horizon, throttle and split-window diagnostics remain. Background read wait includes lookahead and c1 demand; it measures CPU waiting, not proof of GPU overlap. Inspection reports zero verified credit because it exits before setup. Demand waits are the exposed read wait; the MTP verify-window warm worker reads in background scope, so its joins count as hidden wait only, and `hits-inflight` counts the hits that still joined an in-flight read. `STRIX_PLE_GAP_WITNESS=1` (also on with `STRIX_PLE_ROLLING_STATS=1`) is diagnostic only: two timing events on the execution stream bracket the host PLE gather of each eager decode step and each verify window, read after an existing completion point with no new synchronization; at exit `ple-gap eager-decode` / `ple-gap verify-window` print the uncovered stream interval (gpu-gap, split by calls with and without a demand read), host gather time, demand read wait and staging-fence time, and `ple-gap warm-worker` prints the worker's background read wait and lead time. It changes no bytes, launches or synchronizations.
- **Session and prefix ownership:** Session load, live continuation and a follow-up session prompt retain the public warm route; fixed MTP sessions do not acquire rolling turn leases. A plain save of the initial request may finish its current lease after synchronous capture. Prefix-cache restore/import and follow-up prompt routes retain the public prompt-wide PLE planner: their restored numerical state does not carry an owned rolling source window, and a finished owner is never reused as a new rolling prompt. Native qualification of rolling restore ownership remains pending.
  - **Fallback notice:** Automatic setup errors, including unsupported O_DIRECT opens and direct probe failures, tear down rolling readers and drop all credit. A fresh complete resident admission must pass before warming or prompt mutation; failure clearly refuses and never disables MTP. Required reclaim refuses without substitution. Post-admission read errors fail closed with a nonzero exit: mutated target/predictor state has no pristine transactional replay checkpoint, even before token publication. A fresh invocation is required. No rolling route silently substitutes buffered reads. Unsupported-route witnesses name the first applicable exclusion (for example `mtp-copy-wide-rows`, `mtp-golden-dump`, `mtp-sample-timing-schedule`, `mtp-metadata-only` or `raw-recording`). The [shipped qualification table](engine/qsa-committed-pool.md) specifies defaults and explicit opt-ins.
- **Exactness evidence:** Hashing, stored rows, IQ4_NL decoding, BF16 conversion, destination offsets and GPU arithmetic are unchanged. CPU tests cover aligned/coalesced direct reads, EOF/EINTR/read failures, queue draining, in-flight deduplication, adversarial cap and decode-LRU pressure, and literal byte equality across 200,000-position plain and MTP prefill/decode streams with the model mapping protected against reads. These tests do not establish native GPU state/logit/token identity or throughput. Native capacity, fidelity and complete-workload qualification remain required.
- **Off switch:** STRIX_PLE_RECLAIMABLE=0
- **Measured gain:** Historical prompt-wide admission supports T8192 at 128K/262K; rolling native qualification is pending. No isolated speed attribution.
- **Implementation / evidence:** [Admission](../include/strix/ple_reclaim.hpp), [implementation](../src/ple_reclaim.cpp)
- **Decode warming:** with rolling residency, MTP decode loads each verify window's PLE pages during the draft phase; see [PLE verify-window warming](#qwen-ple-warm).

<a id="qwen-ple-warm"></a>

### PLE verify-window warming

**Engine:** `qwen`. **Control:** `STRIX_PLE_WINDOW_WARM`. **Default:** ON.

Under rolling PLE residency a verify window's PLE step reads its table rows (16 per window row) with O_DIRECT
reads, about 3.4 ms per R8 window, while the GPU waits after layer 0. The MTP draft loop now reports each window
row's input token as soon as the host knows it: the pending token when the draft chain starts, and each draft after
its draft step. The row's table row ids are hashed from the last published n-gram history exactly as the window
hashes them, and a background thread loads their pages into the rolling decode cache. The window itself is
unchanged; its leased gather finds the pages cached.

- **Preconditions:** MTP decode with a rolling-residency decode turn (`STRIX_PLE_RECLAIMABLE` auto/required with
  rolling active). Without a turn (plain mapping, rolling off) the item is inert.
- **Automatic selection:** On unless `STRIX_PLE_WINDOW_WARM=0`, `STRIX_QPF2K_DEFAULTS=0` or `STRIX_BASELINE=1`.
- **Fallback notice:** Rows guessed from a stale history, rejected or padded rows and min-p stops only leave warm
  pages that the fixed 256 MiB decode cache replaces; warming errors are counted and ignored.
- **Exactness evidence:** Exact by construction: warming never hands bytes to the window. It only admits pages
  into the decode cache that the window's own lease would read; hashing, stored rows, IQ4_NL decoding, BF16
  conversion, staging and GPU arithmetic are unchanged. The fixture `strix-hip-ple-window-warm-tests` compares
  windows with and without warming bitwise (R 1/2/4/8, vocabulary-edge, EOS and repeated tokens, wrong-token and
  stale-history warming) on the plain mapping and on a rolling decode turn; decode A/B token IDs were identical.
- **Off switch:** STRIX_PLE_WINDOW_WARM=0
- **Measured gain:** 1K-token decode, MTP G70 preset, 2 interleaved rounds: code +1.1 % (58.70 -> 59.36 tok/s),
  code at R8 +0.5 %, prose +1.0 %, prose at R8 +1.0 %. Traced R8: window PLE host gather 3.4 -> 0.87 ms; the
  idle gap before the PLE projection disappears from the top idle list.
- **Diagnostics:** `STRIX_CYCLE_TIMING=1` prints `window PLE warm:` (rows warmed, pages read, warm time, window
  rows matched, warm completion relative to the window start).
- **Implementation / evidence:** [warming](../src/hip_ple_launcher.hip), [decode cache](../src/ple_rolling.cpp),
  [fixture](../tests/hip_ple_window_warm_tests.hip)

<a id="qwen-ple-preissue"></a>

### PLE decode pre-issue

**Engine:** `qwen`. **Control:** `STRIX_PLE_PREISSUE`. **Default:** ON (plain eager CLI decode only).

Under rolling PLE residency an eager decode step reads its 16 table rows with O_DIRECT reads when the host reaches
the PLE step, after it has enqueued the embedding and layer 0; on a cache miss the stream can wait for the read.
The step's lookup is already started at step entry; with pre-issue that start also issues the rows' reads on a
parked helper of the file-mapped backend, through the same rolling source the gather uses, with an empty copy. The
gather itself is unchanged and finds the pages ready or joins them in flight.

- **Preconditions:** plain CLI decode (no `--mtp`) with rolling residency active; only after the prompt is consumed.
  MTP sessions, verify windows, prompt blocks, HTTP serving, cohorts and distributed stages keep the plain path.
- **Automatic selection:** On unless `STRIX_PLE_PREISSUE=0`, `STRIX_QPF2K_DEFAULTS=0` or `STRIX_BASELINE=1` (the
  master switches win over an explicit `=1`). Refused as an explicit setting on YaRN routes, like
  `STRIX_PLE_WINDOW_WARM`.
- **Exactness evidence:** Exact by construction: the helper never writes a destination; hashing, stored rows, IQ4_NL
  decoding, BF16 conversion and GPU arithmetic are unchanged. The helper is owned by one backend (not copyable or
  movable) and joined on every exit of `finish()`, in `cancel()` and on destruction. Eager 1K and 16K, ON vs OFF:
  full logits and the prompt/final target-state digests equal; generated token IDs equal in every timing arm.
- **Off switch:** STRIX_PLE_PREISSUE=0
- **Measured gain:** eager decode, `--generate 40`, fresh process per arm, 10 ABBA blocks (20 pairs) per cell,
  witness off: 1K 41.127 -> 41.089 ms/step (-0.09 %, 13/20 pairs faster), 16K 43.967 -> 43.954 ms/step (-0.03 %,
  11/20). GPU-visible PLE gap per token (witness turns, 20 pairs): 1K 0.112 -> 0.097 ms, 16K 0.281 -> 0.228 ms.
  Kernel 7.4.0-rc1 on the measuring node.
- **Diagnostics:** `STRIX_PLE_GAP_WITNESS=1` (see the rolling controls above) prints the uncovered stream interval
  per eager decode step.
- **Implementation / evidence:** [backend](../src/ple_embedding_lookup.cpp), [route gate](../apps/hip_decode_token_main.cpp),
  [witness](../include/strix/ple_gap_witness.hpp), [tests](../tests/ple_embedding_lookup_tests.cpp)

<a id="qwen-defaults"></a>

<a id="exact-compact-indexed-key-attention-output"></a>

### Exact compact QSA attention output

**Engine:** `qwen`. **Control:** `STRIX_QPF2K_COMPACT_IMAGES`. **Default:** ON for eligible full-T score-ring owners.

The already BF16-rounded attention output uses half-size BF16 storage, with exact
FP32 widening at projection and diagnostic readers. The controls below govern the
QSA and GDN projection workspaces independently. `STRIX_QPF2K_COMPACT_IMAGES=0`
restores FP32 output containers after restart. Calculated memory saving: 96 MiB per T8192 owner.
Native local CI passed host/HIP fixtures and the 32K last-row bitwise logit check.
Interleaved A/B was neutral within noise (OFF 19.95 s, n=2, versus default 20.09 s);
no speed gain claimed. Numerical identity is unchanged; physical execution identity
and workspace pricing change. The seven-state-payload comparison remains open
and nonblocking. See the
[reader audit and native gate](engine/prefill/compact-stage-images.md). No measured gain is claimed.

### Compact QSA projection inputs

**Engine:** `qwen` (HIP). **Control:** `STRIX_QPF2K_COMPACT_INPUTS`. **Default:** `1` in every tier on HIP builds (Qwen4 EXACT native identity); `0` restores the incumbent. The Qwen4 EXACT check at 96 and 1K rows matched logits and tokens with the fused kernel traced.

HIP builds include the FP32 and BF16 kernel forms. The row and tiled input
projection sites select storage through a trait. The runtime reports
`compact_qsa_inputs_admission` through effective config.

Set `1` before startup to store the already BF16-rounded Q/gate, K and V in
BF16 for eligible full-T score-ring workspaces. Readers widen the same bits.
The calculated workspace saving is 208 MiB at T8192 for the Flash Next fixture.
`0` restores the FP32 containers. CLI and HTTP report the switch through the
shared profile resolver. Integrated identity and timing remain pending.

**Tier ·** EXACT schedule. **Evidence ·** pending integrated run.

### Fused QSA norm, RoPE and KV append

**Engine:** `qwen` (HIP). **Control:** `STRIX_QSA_NORM_APPEND`. **Default:** `1` in every tier on HIP builds (Qwen4 EXACT native identity); `0` restores the incumbent. The Qwen4 EXACT check at 96 and 1K rows matched logits and tokens with the fused kernel traced.

Set `1` before startup to combine the wave norm, the raw index key store
and KV append on admitted direct and batched prefill groups with BF16 KV. The
fused launch keeps the separate wave launch's row-packed wave mapping and reads
the group's RoPE coefficient table, so it adds no trigonometry or workgroup
barrier. The shared wave body reads either FP32 or compact BF16 inputs. `0`
restores the separate launches. Native identity checks cover both workspace formats, and
an interleaved timing check covers launch count and prefill time.

**Tier ·** EXACT schedule. **Evidence ·** pending integrated run.

### Compact GDN prefill projection workspace

**Engine:** `qwen` (HIP). **Control:** `STRIX_GDN_PREFILL_BF16_WORKSPACE`. **Default:** `0` in every tier pending native checks.

HIP builds include both GDN workspace forms.

Set `1` before startup to store T-row GDN QKV and Z projections in BF16 while
retaining FP32 normalized Q/K and recurrent state. On all-Q8 known prefill,
`STRIX_PREFILL_GDN_Q8_ROWS=1` also selects the wide entry. `0` restores FP32
projection storage. Qualification requires a run that exercises the compact
consumer and checks identity, register usage, scratch and timing.

**Tier ·** EXACT schedule. **Evidence ·** pending integrated run.

### Combined QPF2K and wrapper defaults

**Engine:** `qwen`. **Control:** `STRIX_QPF2K_DEFAULTS`. **Default:** ON.

Supply unset per-item values; retain explicit overrides. The 13 QPF2K items and nine admitted wrapper settings are listed individually below.

- **Preconditions:** Eligible tiled operators and selected numerical identity; the decoder resolver admits wrappers only for the single-session automatic route.
- **Automatic selection:** Historical tiled items and route-gated PLE auto may initialize before main. Nine wrappers are deferred until decoder admission. QSA/HC masks are supplied with a newly defaulted parent enable. Injected items are tracked and suppressed per GSQ owner after lazy caching, preserving explicit environment values.
- **Fallback notice:** No general initializer notice. Operators retain guards; GSQ no longer requires disabling defaults just to run. Explicit unqualified GSQ controls still fail validation.
- **Exactness evidence:** Tokens and terminal FP32 logits digests match the reference for the selected profile pair, including 32K/64K/128K/262K. Fast FP16 prefill is exact relative to its own reference, not bit-identical to dense-A8 serial prefill; longer-context fidelity remains outside the 8192 qualification.
- **Off switch:** STRIX_QPF2K_DEFAULTS=0 in a fresh process with individual overrides unset; --baseline / STRIX_BASELINE=1 additionally suppresses controlled explicit environment items and restores historical policy.
- **Measured gain:** Combined 32K 25.95 -> 23.49 s (-9.5%); later 22.03 s is a separate measurement
- **Implementation / evidence:** [Default table](../include/strix/qpf2k_defaults.hpp)

#### The 13 QPF2K defaults

Each item inherits its linked operator's preconditions, automatic selection, fallback and same-identity gates.
An explicit `=0` disables its feature and also declines the new automatic CLI route. QSA mask `0x57`
disables only stage batching; HC mask values select folds. Use explicit tiling to hold the profile pair fixed for A/B.

| Environment | Default | Off | Operator detail |
|---|---|---|---|
| `STRIX_QPF2K_SCHED` | `14` | `STRIX_QPF2K_SCHED=0` (bit 2 only: `STRIX_QPF2K_SCHED=12`) | [Merged tails, lazy tail owners and deferred block completion](#qwen-schedule) |
| `STRIX_QPF2K_DENSE` | `1` | `STRIX_QPF2K_DENSE=0` | [Register-blocked dense projections](#qwen-dense) |
| `STRIX_QPF2K_GDN` | `1` | `STRIX_QPF2K_GDN=0` | [GDN recurrence, gates batching and core16](#qwen-gdn) |
| `STRIX_QPF2K_GDN_GATES_BATCH` | `1` | `STRIX_QPF2K_GDN_GATES_BATCH=0` | [GDN recurrence, gates batching and core16](#qwen-gdn) |
| `STRIX_QPF2K_QSA` | `1` | `STRIX_QPF2K_QSA=0` | [QSA stages and stage batching](#qwen-qsa) |
| `STRIX_QPF2K_QSA_MASK` | `0x2257` | `STRIX_QPF2K_QSA_MASK=0` | [QSA stages and stage batching](#qwen-qsa) |
| `STRIX_QPF2K_HC` | `1` | `STRIX_QPF2K_HC=0` | [HC folds, output v3 and band 16](#qwen-hc) |
| `STRIX_QPF2K_HC_MASK` | `14` | `STRIX_QPF2K_HC_MASK=0` | [HC folds, output v3 and band 16](#qwen-hc) |
| `STRIX_QPF2K_HC_OUTPUT3` | `1` | `STRIX_QPF2K_HC_OUTPUT3=0` | [HC folds, output v3 and band 16](#qwen-hc) |
| `STRIX_QPF2K_HC_OUTPUT3_BAND` | `16` | `STRIX_QPF2K_HC_OUTPUT3_BAND=0` | [HC folds, output v3 and band 16](#qwen-hc) |
| `STRIX_QPF2K_MOE_DA16` | `1` | `STRIX_QPF2K_MOE_DA16=0` | [Routed MoE operand image and route setup](#qwen-moe) |
| `STRIX_QPF2K_MOE_ROUTE` | `14` | `STRIX_QPF2K_MOE_ROUTE=0` | [Routed MoE operand image and route setup](#qwen-moe) |


<a id="qwen-schedule"></a>

### Merged tails, lazy tail owners and deferred block completion

**Engine:** `qwen`. **Control:** `STRIX_QPF2K_SCHED=14`. **Default:** auto.

Bit 4 merges eligible tail work into the main arena; bit 8 allocates only the tail owners the prompt ladder uses.
Bit 2 (SCHED bit 2, see the row below) lets a headless tiled block that another block of the same owner follows end
without its host fence; that next block runs its completion checks before it publishes anything.

- **Preconditions:** Tiled full rows; merged tails require terminal-row output and exclude the dense8 fast component. Lazy owner pruning requires a single known CLI prompt without serving, import, prefix caches, cohorts, lookup or wide-copy work.
- **Automatic selection:** The defaults bundle supplies 14 (bits 2, 4 and 8). Ineligible pruning retains the full tail-owner ladder; ineligible merging retains the configured chunks.
- **Fallback notice:** No ordinary decline line. Requesting merged/balanced scheduling with dense8 throws STRIX_QPF2K_SCHED bits 4/16 (merged / balanced prefill blocks) exclude the dense8 prefill component.
- **Exactness evidence:** The qualification campaign compared 1K code and 8K prose receipts, terminal FP32 logits FNV and generated tokens against the unchanged reference. Repeat with the same prefill/decode identity; changing arithmetic profiles is a separate quality comparison.
- **Off switch:** STRIX_QPF2K_SCHED=0
- **Measured gain:** -
- **Public evidence:** [Qwen results](performance.md#qwen-prefill-and-defaults), [chunk cursor](../src/known_prompt_chunks.cpp)

#### Router overlap

`STRIX_QPF2K_ROUTER_OVERLAP=1` (default 0; tiled prefill only; EXACT schedule) enqueues a routed layer's full-row router
step on the block owner's side stream and the layer's shared-expert step on the owner's stream, so the two run at the
same time; the routed experts, the first reader of the routes, wait for the router's join event. The router's kernels,
launch arguments and buffers are the serial schedule's (only the stream of its launches differs), so routes, logits and
state are the serial bytes. Host policy in `include/strix/prefill_router_overlap.hpp` keeps the serial order whenever
the step observer reads that router step or the route tap reads the router's output, a router handoff record (shared
gate, validated routes) is live, the step touches persistent state, the block has fewer than 16 rows, or the two steps'
buffers are not proven disjoint as strided row families; every other step, and the end of the block, joins the router
first. The observer rule is per step: the MTP tap observer of the default route names the tap step alone and does not
decline a router, while an observer without a step predicate (step dumps) declines every router. The first device run
(gfx1151, default MTP route) declined all 40 routers of every block because the rule then was per block; the per-step
rule has host checks only. With `STRIX_QPF2K_SCHED` bits 1 / 64 the shared expert is detached after the router's join
instead (no overlap with the router). Each block prints
`qpf2k router overlap block rows=R forked=F overlapped=O serial=S declined=D` followed by the declines by reason
(for example ` step-observer=40`). Host checks: `tests/prefill_router_overlap_tests.cpp`. No device receipt of an
engaged run yet: the lever stays off until an identity run (tokens, logits and state digests against `=0`) and an
interleaved timing exist. YaRN refuses the variable by name until its classification is recorded.

| Item | Detail |
|---|---|
| Default | Off |
| Off switch | `STRIX_QPF2K_ROUTER_OVERLAP=0` (or unset); `--baseline` |
| Measured gain | - (device timing pending) |
| Exactness | Same kernels, operands and buffers; stream ordering only. Device identity receipt pending. |

#### SCHED bit 2: deferred block completion

| Item | Detail |
|---|---|
| Default | On (part of the default `14`) on the main CLI known-prompt path |
| Off switch | `STRIX_QPF2K_SCHED=12` (keeps bits 4 and 8) |
| Measured gain | Plain command, tokens identical: 128K TTFT 84,132 -> 83,255 ms (-1.04 %, seven deferred blocks, release build); 32K neutral on the current route (2 x T16384, one boundary; five paired rounds -0.1 / -0.2 / +6.6 outlier / -0.7 / +0.1 %). On the earlier T8192 route: 32K 20,933 -> 20,734 ms (-0.95 %, three paired rounds) and 21,809 -> 21,396 ms (-1.9 %, n=4/5); 128K -0.8 % |
| Exactness | Same kernels, rows and order; only the host fence moves. A failed completion check or any exception while a block is unchecked poisons the session before any output. The last block of a prompt always fences. |
| Inert | MTP bridge, HTTP serving and cohorts never defer a block. They plan, certify and key their caches with bit 2 masked (cache-family qualification, the batch plan identity and the prefix-state storage namespace), so the default and an explicit 14 compare as 12 there and prefix-cache entries written under the former default 12 still hit. A CLI prefix-state cache run with a defaulted schedule keys the same way; a CLI run that defers binds 14. |
| Dropped | YaRN: a defaulted schedule resolves to 12 (an explicit 14 is still refused). CLI prefix-state cache: with a defaulted schedule bit 2 is dropped for the run, so full-T boundaries stay save/resume points; an explicit 14 keeps bit 2 and those runs have no save points after a deferred block. |
| Excluded | Baseline, `STRIX_QPF2K_DEFAULTS=0` and GSQ checkpoints (the same exclusion as the other QPF2K items); teacher-forced scoring and all-row heads (no headless block). |
| Batch certification | Batch certification runs on the MTP bridge, where bit 2 is inert: the default and an explicit 14 certify as 12. |

<a id="qwen-dense"></a>

### Register-blocked dense projections

**Engine:** `qwen`. **Control:** `STRIX_QPF2K_DENSE=1`. **Default:** auto.

Reuses dense projection tiles across prompt rows while preserving the operand image and K order.

- **Preconditions:** Fast FP16 prefill dense sites, supported Q8_0 widths/segments/alignment and uniform strides; default minimum 1024 rows at GDN input and shared gate/up, 512 at other sites. The site mask defaults to all six sites; STRIX_QPF2K_DENSE_MIN_ROWS can override the threshold.
- **Automatic selection:** Selects supported sites at or above their row threshold; otherwise keeps the preceding projection.
- **Fallback notice:** Silent eligibility fallback. STRIX_QPF2K_DENSE_TRACE=1 prints qpf2k dense tiled: first launch ... when selected, not a decline line.
- **Exactness evidence:** The tiled dense fixture suite checked 120/120 bitwise cases; also use the whole-engine receipt/logit/token comparison. The source target is strix-hip-dense-f16-tiled-tests.
- **Off switch:** STRIX_QPF2K_DENSE=0
- **Measured gain:** -
- **Public evidence:** [Qwen results](performance.md#qwen-prefill-and-defaults), [dense selector](../src/hip_dense_f16_tiled.hpp)
- **WMMA register banks:** form 4 issues its WMMAs with A and B pinned to VGPR banks other than the accumulators' (STRIX_QPF2K_WMMA_PIN). It is an independent switch read once per process, not one of the QPF2K resolver defaults: on unless set to `0`, and `=0` only restores the compiler's register assignment (route selection is unchanged). Register assignment only: the same instructions on the same values. The accumulator bank is chosen by the compiler; `tools/check_wmma_banks.py` checks each build (distinct banks, tied and disjoint D, zero scratch, at most 192 VGPRs).
- **GDN input vector epilogue:** `STRIX_QPF2K_GDN_VEC_EPILOGUE` defaults ON (only `0` disables it), read once per process; eligible aligned outputs retain the same per-element BF16 rounding and use 16-byte stores through the shared tiled epilogue. `=0` restores the scalar kernels; unpinned scratch-A keeps scalar stores.
- **Dense vector epilogue and lean form as site traits (default on, bitwise):** a tiled site opts in with `dense_vector_store` (a bit) plus `vector_store_supported()` / `store4()`, or with `dense_lean_site` (form 4, lean pinned). `STRIX_QPF2K_DENSE_VEC_SITES` (default 69 = GDN in, QSA q|k|v, GDN in as BF16 rows; =1 the former default, =0 off; bits 1 GDN in, 2 GDN out, 4 QSA q|k|v, 8 QSA out, 64 GDN in as BF16 rows, the FAST route) and `STRIX_QPF2K_DENSE_LEAN_SITES` (default 40; =0 the former default; 8 QSA out with BF16 input rows, 32 shared down) select them. Qwen one node, T 8192, logits identical in every arm: `VEC_SITES=79` + `LEAN_SITES=40` measured exact -35 ms, FAST -67 ms per request; bits 2 and 8 of `VEC_SITES` measured no gain (69 is the recommended mask).

<a id="qwen-gdn"></a>

### GDN recurrence, gates batching and core16

**Engine:** `qwen`. **Control:** `STRIX_QPF2K_GDN=1; STRIX_QPF2K_GDN_PARTS=55; STRIX_QPF2K_GDN_GATES_BATCH=1`. **Default:** auto.

Uses the exact recurrence forms, batches gates and feeds eligible dense output directly from FP16 core rows through the tiled kPre projection path.

- **Preconditions:** Eligible GDN prefill rows and supported lane/column shapes. Core16 additionally needs dense FP16 (not dense G64), tiled rows in multiples of 32, output site enabled, at least 2048 rows by default, value width 6144, head dimension 128, uniform core/output strides and a supported dense output site; graph capture declines it. The FP16 core consumer must be admitted before the producer drops FP32 rows.
- **Automatic selection:** The initializer enables GDN and gates batching; eligible layouts use the core16 output path automatically; the GDN reader defaults PARTS to 55. Shape, check-mode and consumer guards retain the older forms.
- **Core launch:** Cores default to plain launches on the caller's stream instead of the cooperative queue: on Linux 7.4, an eviction/restore of the process queues while a cooperative core ran could leave it waiting forever and hang prefill. Arrival tickets form value-head pairs in arrival order, so pairing does not depend on physical dispatch order. The two halves still exchange norm sums through a pair-local wait; tickets do not establish deadlock freedom under arbitrary preemption/restore. A single-workgroup core containing both halves, with no inter-block wait, is the follow-up.
- **Launch policy:** `STRIX_QPF2K_GDN_COOP_LAUNCH=0` (or unset) selects plain; `=1` is the cooperative OFF arm. Both retain the historical cooperative-support, per-block occupancy and whole-grid capacity admission, so the policy changes only the launch call, not variant selection. Both retain ticket pairing. The value is read once per process; use a fresh process for each arm. `--print-effective-config` reports the requested environment value and effective `plain` / `cooperative` policy under `gdn_core_launch`.
- **Fallback notice:** Ineligible forms fall back without a general decline line. Check modes retain FP32 core rows. Diagnostic output is QPF2K GDN check: ... differ ... or GDN prefill check: ... differ ....
- **Exactness evidence:** STRIX_QPF2K_GDN_CHECK=1 and STRIX_GDN_PREFILL_CHECK=1 compare written bytes; require zero differences. Whole-engine receipts and operand-identity checks cover the qualified special-value/NaN order.
- **Launch-change validation:** Linux 7.4, 16K YaRN prompt: 0 hangs in 8 runs (3 in 4 with the cooperative launch); terminal-logits fnv64 and tokens equal to the previous build at 16K and 32K in both launch arms; `STRIX_QPF2K_GDN_CHECK=1` differ 0 in both launch arms; 32K prefill unchanged (ABBA, +-0.0 %). These results describe the measured scope, not arbitrary preemption/restore safety. In fresh processes, `STRIX_QPF2K_GDN_CHECK=1` compares q/k, gates, FP32 core rows, conv history and recurrent state against production from identical inputs; require `differ 0` in both launch arms. It excludes the core16 output projection. Coverage beyond the measured scope includes 8-row and Chunk-16 dispatch, four-column, plain/pipe/lean and witness routes, NaN-triggered fallback, and separate same-profile core16 output/logit/state checks.
- **Off switch:** STRIX_QPF2K_GDN=0; independently STRIX_QPF2K_GDN_GATES_BATCH=0 (one at a time); STRIX_QPF2K_GDN_CHUNK16=0 keeps the 8-row core ([Chunk-16 core](#qwen-gdn-chunk16))
- **Measured gain:** -
- **Public evidence:** [Qwen results](performance.md#qwen-prefill-and-defaults)

<a id="qwen-gdn-chunk16"></a>

### GDN Chunk-16 core (length-gated)

**Engine:** `qwen`. **Control:** `STRIX_QPF2K_GDN_CHUNK16` (unset = auto, `1` = every eligible call, `0` = off); `STRIX_QPF2K_GDN_CHUNK16_MAX_ROWS`. **Default:** auto (calls of at most 4,096 rows).

The decay-NaN dispatch block pairs of the fused GDN core run 16-row chunks with one key / query / value stage instead of 8-row chunks with two: half the barriers and norm exchanges per row, five blocks per WGP. The next chunk's rows are committed after a barrier that follows every wave's last read, and its v conv is formed after every wave has read its outputs into registers. The selection is per call (bit-identical either way).

- **Preconditions:** STRIX_QPF2K_GDN fused lean core on the decay-NaN dispatch route (PARTS bits 4|16|32, not the 4-column core, not the witness core), call rows a multiple of 16 and at most kQpf2kChunk16MaxRows (4,096; STRIX_QPF2K_GDN_CHUNK16_MAX_ROWS overrides it for crossover measurements). Both launch modes require both padded Chunk-16 kernels (Nan 2 pinned, Nan 1 paired; Opt 6, 25,600 B LDS) to pass the same per-block and whole-grid capacity admission, else the 8-row kernels. The unpadded rows (Opt 2054, 24,064 B) measured slower than the 8-row kernels and run only when forced (=1). The norm ring grows to 16 rows only once such a call runs.
- **Automatic selection:** Auto when unset (or any value other than `0` / `1`); `=1` takes every eligible call whatever its length; `=0`, `--baseline`, `STRIX_QPF2K_DEFAULTS=0` and the GSQ profile run the 8-row kernels; `--print-effective-config` reports it under `long_context_items`. Read once per process.
- **Fallback notice:** Calls that are not a multiple of 16 rows, longer than the limit, or whose padded Chunk-16 kernels fail capacity admission run the 8-row kernels in both launch modes; the residency line names the variant (`chunk 16 single stage`, `... unpadded` when forced, `not this variant`).
- **Exactness evidence:** Bit-identical by construction (same per-row arithmetic, norm order, conv values and FP32/CORE16 stores; only the chunk length, stage count and barrier placement change). STRIX_QPF2K_GDN_CHECK byte compare of every layer: auto T 2048, forced T 4096 and T 8192, all differ 0 (FP32 outputs); CORE16 (FP16) route at T 4096: terminal-logits fnv64 digest and 32 generated tokens equal to STRIX_QPF2K_GDN_CHUNK16=0 (T 1024 digest equal on the FP32 route).
- **Off switch:** STRIX_QPF2K_GDN_CHUNK16=0
- **Measured gain (before the launch change):** gdn_core per call (rocprofv3, fresh process per run, ABBA, one node): T 1024 37.46 -> 35.75 ms (-4.6 %), T 2048 -1.1 %, T 4096 -0.8 %, T 8192 +0.4 %; 8192- and 16384-row calls of 17.7K / 32K prompts +2 / +5 %. Hence the default takes calls of at most 4,096 rows (kQpf2kChunk16MaxRows), the last measured winning point. About 1-2 ms of core time per short prompt; no resolved TTFT change. These historical results do not measure the changed launch binary.
- **Implementation / evidence:** [GDN core kernel](../src/hip_gdn_qpf2k_prefill.inc), [launcher](../src/hip_gdn_launcher.hip)

<a id="qwen-gdn-chunk"></a>

### Chunked GDN prefill on FP16 WMMA (FAST)

**Engine:** `qwen`. **Control:** `STRIX_QPF2K_GDN_FP16_CHUNK=1` or `--gdn-fp16-chunk 1`. **Default:** OFF (profile `fast`
row `gdn_fp16_chunk`, provisional: applied by `--profile fast`, qualification in progress).

Replaces conv, recurrence and gated norm of the GDN prefill row route with identity `qwen-gdn-fp16-chunk rev 2`
([contract](engine/kernels/gdn-fp16-chunk.md)): 32-row chunks in WY form, FP16 WMMA operands with FP32 accumulation,
FP32 state, decays applied in FP32. Under it the tiled input projection writes its (already BF16-rounded) q/k/v/z
values as BF16 rows for the route.

- **Preconditions:** Prefill row route, head dimension 128, value heads a multiple of key heads (at most 4 per key head).
  Ignored under the baseline and for GSQ checkpoints; other shapes keep the exact route.
- **Fallback notice:** stderr `GDN FAST lever qwen-gdn-fp16-chunk rev 2: ON (...)` or `... shape not supported -> exact recurrence`.
- **Exactness evidence:** Bit-changing by design. Fixture `strix-hip-gdn-fp16-chunk-tests` screens against an FP64 token
  recurrence (relL2 ~4e-4) and checks determinism and aligned-split invariance; model fidelity is qualified separately.
- **Identity:** prefill option `gdn_fp16_chunk` (candidate, tag `gdnchunk16` in the prefill identity name and hash);
  excluded on automatic YaRN MTP and bundle routes like the other candidates; the GDN check modes run the exact route.
- **Memory:** persistent per stream, grow-only: about 211 MiB of chunk scratch plus 256 MiB of BF16 projection rows at
  T8192 (16 key / 48 value heads).
- **Off switch:** unset or `STRIX_QPF2K_GDN_FP16_CHUNK=0`; also `STRIX_PREFILL_EXACT_FP16=1` or
  `--prefill-disable gdn_fp16_chunk` (exact production route).
- **Measured gain:** plain CLI, same build, FAST vs exact: 4K 2.42 → 2.36 s (−2.6 %), 32K 19.61 → 18.81 s
  (−4.1 %), 262K 177.9 → 170.0 s (−4.5 %, one pair). Pending fidelity qualification.

<a id="qwen-hc"></a>

### HC folds, output v3 and band 16

**Engine:** `qwen`. **Control:** `STRIX_QPF2K_HC=1; STRIX_QPF2K_HC_MASK=14; STRIX_QPF2K_HC_OUTPUT3=1; STRIX_QPF2K_HC_OUTPUT3_BAND=16; STRIX_QPF2K_HC_UPCOPY`. **Default:** auto.

Folds admitted inject/norm work and changes the lane-chain output schedule; band 16 permutes CTAs without changing sums.

- **Preconditions:** Eligible full-row HC shapes, supported norm/weight types and non-overlapping buffers; v3 requires HC enabled. Optional up-weight copy requires scratch.
- **Automatic selection:** The bundle supplies HC mask 14, output v3 and band 16; the up-weight copy is on with v3 unless disabled.
- **Fallback notice:** Unsupported folds keep original launches silently. If optional copy allocation fails or a site exceeds scratch, read the original weights; do not fail the call merely for that copy.
- **Exactness evidence:** STRIX_QPF2K_HC_CHECK=1 compares every replaced launch byte for byte and prints qpf2k HC check ... differ .... Require zero differences; band fixtures passed 519/519 and engine logits/tokens matched.
- **Off switch:** STRIX_QPF2K_HC=0; independently STRIX_QPF2K_HC_OUTPUT3=0, STRIX_QPF2K_HC_OUTPUT3_BAND=0 or STRIX_QPF2K_HC_UPCOPY=0
- **Up-copy scratch:** the up-weight copy scratch (one image of the largest prompt HC geometry, about 3.5 MB) is reserved with the HC prefill pools at owner setup when the owner takes the FP16 WMMA HC forms and at least 256 rows, so the first long prompt does not allocate it inside its timed prefill. `STRIX_QPF2K_HC_UPCOPY_SETUP=0` restores the first-use allocation; stderr reports the setup reservation or the first-use allocation with its host time. Same copied bytes either way (scratch placement only).
- **Measured gain:** HC v3/band: 32K -0.52 s (-2.2%); 4K -54 ms (-1.8%)
- **Public evidence:** [Qwen results](performance.md#qwen-prefill-and-defaults)

<a id="qwen-qsa"></a>

### QSA stages and stage batching

**Engine:** `qwen`. **Control:** `STRIX_QPF2K_QSA=1; STRIX_QPF2K_QSA_MASK=0x2257`. **Default:** auto.

Uses admitted exact stage implementations and batches independent stages with bit 0x200.

- **Preconditions:** Stage batching requires mask bits 0x3 as well as 0x200; normal eager prefill, 1..256 complete 64-row groups with no partial tiles, grouped norm enabled, BF16 KV and pooled-key storage. Index geometry is four heads of dimension 128, 16-byte aligned queries and prefixes bounded by pool capacity and 65536 blocks. The norm tensors share a weight format, have power-of-two dimensions 2..256, and admit the rotary geometry (half rotary dimension <=64). Rows need contiguous positions and common raw/KV owners, geometry, norm owners, journal, compression ratio and top-k. Private device tables/maxima and pinned descriptors must allocate before any launch/state write. Windows, cohorts, graphs, int8 KV, explicit tiled diagnostics and self-check modes keep their existing paths.
- **Automatic selection:** The bundle supplies QSA=1 and mask 0x2257 (bit 13 = attend occupancy, mask 0x257 turns only that off); ineligible stage shapes keep their prior implementation.
- **Fallback notice:** Without tracing, stage-batch declines are silent and keep the per-group path. With STRIX_QPF2K_QSA_TRACE=1 and bit 0x200 requested, a decline prints qpf2k qsa stage_batch groups 0 pool 0 range 0 score 0 rope 0 norm 0 store 0 fallback 1. HIP execution errors propagate without retry after partial execution.
- **Exactness evidence:** The qualification campaign compared 1K code and 8K prose receipts, terminal FP32 logits FNV and generated tokens against the unchanged reference. Repeat with the same prefill/decode identity; changing arithmetic profiles is a separate quality comparison. Stage-batching qualification additionally compared terminal logits and 1K code/8K prose receipts. Attend occupancy (bit 13): its kernel copy is byte-compared with the production attend kernel in 460 fixture cases (single and multiple 64-row groups, causal/visible tails, padded union chunks); terminal logits FNV and tokens equal at 4K, 17.7K, 32K and 131K.
- **Off switch:** STRIX_QPF2K_QSA=0 for the stages; STRIX_QPF2K_QSA_MASK=0x2057 for stage batching alone; 0x257 for attend occupancy alone (it requires bit 6 and attend batching)
- **Measured gain:** Stage batching: 32K mean -0.39 s (-1.7%); published-build ABBA -0.17 s; 64K -1.6%; attend occupancy: 8192-row attend -8..-17 %, TTFT 32K 22.17 -> 22.03 s, 131K 95.40 -> 93.89 s (-1.5 %)
- **Public evidence:** [Qwen results](performance.md#qwen-prefill-and-defaults), [stage implementation](../src/hip_indexed_attention_launcher.hip)

<a id="qwen-moe"></a>

### Routed MoE operand image and route setup

**Engine:** `qwen`. **Control:** `STRIX_QPF2K_MOE_DA16=1; STRIX_QPF2K_MOE_ROUTE=14`. **Default:** auto.

Produces the FP16 down operand image once; reduces CSR/prologue work and moves the clear into the ordered merge.

On the K-quant grouped prefill envelope, the opt-in `STRIX_PREFILL_MOE_BF16_CODE=1` operand writes the DA16 image directly from the gate/up epilogue in BF16. Down reads the CSR-ordered image and can write compact BF16 slots for the ordered merge. FAST and TURBO can select this operand. With DA16 off or unavailable, the code operand reads the per-row activation buffer and `STRIX_PREFILL_MOE_BF16_CODE_ACTIVATION` selects its storage precision.

On the HIP K-quant grouped prompt route, `--prefill-moe-kquant-bf16-activation 1` or `STRIX_PREFILL_MOE_KQUANT_BF16_ACTIVATION=1` selects the TURBO candidate `moe-kquant-bf16-activation-v1`. FP16 gate/up stores SwiGLU in packed BF16 by token, route slot and feature. The BF16 code-scale down consumes it directly, bypassing the slot maximum and DA16 conversion. The candidate uses the loaded Q4_K or Q5_K gate/up and Q4_K, Q5_K or Q6_K down tensors. The switch defaults to 0 after Qwen4 TURBO prefill took 3.7% longer at 8K and 4.1% longer at 32K on gfx1151. The generated gfx1151 code shows why: the code-scale down issues 48 BF16 WMMA per wave and 64-column K step where the incumbent FP16 product down issues 32 (the affine-bias products of the code-scale form), decodes its weight codes with more scalar work per step, and gathers the packed rows again in every column tile instead of staging them from the DA16 image; the bytes it saves are 2 of the 4 written once per SwiGLU value. Value `2` selects `moe-kquant-bf16-activation-da16-v2` instead: the same packed BF16 SwiGLU rows and the slot maximum of the stored values, converted by the last gate/up tile of each batch into the incumbent's DA16 FP16 image (one 16-byte load per image word instead of two), with the incumbent FP16 product down unchanged. It differs from the incumbent by one BF16 rounding of the SwiGLU value, halves the bytes written and read back for it, and adds no WMMA, LDS or register use (the gate/up epilogue gains the BF16 rounding, outside its K loop); the plan and its host checks are `include/strix/moe_kquant_activation_plan.hpp` and `tests/moe_kquant_activation_plan_tests.cpp`. A call whose passes cannot all take the DA16 schedule (`STRIX_QPF2K_MOE_DA16=0`, no reserved image, an H32 or W4A4 layer, the calibration tap) runs the incumbent envelope and records one `strix-decline/v1 lever=moe_kquant_bf16_activation requested=2 effective=0` line. Value `2` has no device timing or gate receipt yet and also defaults off. Gate v2 is pending. While it is pending the request resolves only with `--allow-pending` (`STRIX_QWEN_PROFILE_ALLOW_PENDING=1`); otherwise the lever is reported pending and the route keeps its incumbent arithmetic.

The compact BF16 slot dots of the same envelope (`STRIX_PREFILL_MOE_KQUANT_BF16=1` / `STRIX_QWEN_PROMPT_MOE_WMMA_BF16=1`, identity `moe-kquant-bf16-v1`, pending) are a separate lever from the BF16 activation above: the 3.7% / 4.1% figures belong to the activation candidate. Their writers (f16x K-quant down, GSQ and rot-lut FP16 downs) store one packed BF16 pair per lane after an `l ^ 1` lane exchange (`strix::moe_route_bf16_store_pair`): one 64-byte row segment per store instruction instead of two 16-bit stores per lane, and the ordered merges read each column pair with one 32-bit load (`moe_route_bf16_load_pair`). The slot image bits are unchanged (`tests/moe_route_bf16_pair_tests.cpp`); the FP32 default is untouched. Device timing is pending. On a Q4_K gate/up + Q5_1 down file (Qwen4) the envelope runs the qpf2k/moe-mi DA16 schedule, whose down had no writer for this image, so the resolver used to clear the request there (receipt `moe_wmma_rawdots=declined-no-wmma`) and the fused combine / inject kept `FP32 slots`. The mi DA16 down now stores the same packed pairs without the certificate sidecar (`down_prefill_f16x_da16_bf16`, receipt `moe_wmma_rawdots=bf16-q51-da16-unqualified`, witness `qpf2k-moe-mi da16 BF16 slots active`), admitted by `strix/moe_q51_prompt_plan.hpp` (tunes 80 / 82 / 88, DA16 on, no core2 / SMALL / route I8) plus a one-time resource check against the FP32 down; a call outside that schedule keeps FP32 slots with a decline row (`tests/moe_q51_prompt_plan_tests.cpp`).

- **Preconditions:** Production Q4_K/Q5_K gate/up, supported down type and fast FP16 prefill tunes 80/82; DA16 uses the admitted gate/up output image.
- **Automatic selection:** Injected defaults are filtered per GSQ owner for all controlled readers, including DA16/ROUTE; explicit environment values are preserved. Explicit ROUTE is rejected until separately qualified; explicit `STRIX_QPF2K_MOE_DA16=1` runs the GSQ form on the GSQ FP16 prefill (the last gate/up tile writes the same FP16 halves the down would convert, the down stages them as a copy: same bytes; diagnostic tunes 256/512/1024 keep the base down).
- **Fallback notice:** Defaulted GSQ decline has no separate warning. Explicit GSQ ROUTE throws STRIX_QPF2K_MOE_ROUTE is not qualified with the GSQ prefill profile. GSQ DA16 without a reserved image prints `qpf2k MoE GSQ FP16 prefill: DA16 image not reserved for this shape: base down` once.
- **Exactness evidence:** The qualification campaign compared 1K code and 8K prose receipts, terminal FP32 logits FNV and generated tokens against the unchanged reference. Repeat with the same prefill/decode identity; changing arithmetic profiles is a separate quality comparison. Routed-MoE known-row fixtures check operator equality; do not use diagnostic skip-work tune bits for exactness.
- **Off switch:** STRIX_QPF2K_MOE_DA16=0 or STRIX_QPF2K_MOE_ROUTE=0, separately
- **Measured gain:** -
- **Public evidence:** [Qwen results](performance.md#qwen-prefill-and-defaults)

<a id="qwen-router"></a>

### Router selection and activation staging

**Engine:** `qwen`. **Control:** `STRIX_PREFILL_ROUTER_SELECT; STRIX_ROUTER_STAGE_ACT`. **Default:** ON.

Runs one wave per row for selection and stages reusable activations.

- **Preconditions:** Admitted router-row layouts; staged activation form must fit the supported shape/LDS limits.
- **Automatic selection:** Selection is on unless =0. Activation staging defaults on (mode 2 at the scalar/window reader); unsupported cases use the older forms.
- **Fallback notice:** No ordinary decline line. STRIX_PREFILL_ROUTER_CHECK=1 is a synchronizing diagnostic for router logits, not an automatic fallback notice.
- **Exactness evidence:** The qualification campaign compared 1K code and 8K prose receipts, terminal FP32 logits FNV and generated tokens against the unchanged reference. Repeat with the same prefill/decode identity; changing arithmetic profiles is a separate quality comparison. The router diagnostic compares against logits_kernel<2>; selection still needs route IDs/weights and engine token checks.
- **Off switch:** STRIX_PREFILL_ROUTER_SELECT=0 or STRIX_ROUTER_STAGE_ACT=0, separately; these are outside the QPF2K master initializer
- **Measured gain:** -
- **Public evidence:** [Qwen results](performance.md#qwen-prefill-and-defaults), [router readers](../src/hip_moe_route_launcher.hip)

### Admitted decoder wrapper settings

Each setting below is injected only after the plain CLI route is admitted. Ordinary unsupported shapes keep the prior launcher without a general decline line; execution failures propagate. Each uses whole-engine token/logit digest gates within the selected identity. No isolated gain is attributed to these nine settings.

<a id="qwen-intprefill-dense-rows"></a>

### Dense row batching

**Engine:** `qwen`. **Control:** `STRIX_INTPREFILL_DENSE_ROWS`. **Default:** 512.

Batch supported Q8-weight dense projections into 512-row fast-FP16 prefill work.

- **Preconditions:** Fast-FP16 prefill; supported Q8 projection widths, uniform input/output strides and a complete 512-row block; otherwise keep the previous projection.
- **Automatic selection:** Unspecified value becomes 512 only after decoder admission; explicit values win.
- **Fallback notice:** Unsupported operator shapes retain the prior launcher without a general decline notice. Declined routes do not receive this wrapper default.
- **Exactness evidence:** Qualified profile-pair token IDs and terminal FP32 logits digests match; hold T, capacity and arithmetic fixed for operator comparisons.
- **Off switch:** STRIX_INTPREFILL_DENSE_ROWS=0
- **Measured gain:** No isolated measurement

<a id="qwen-prefill-pipe"></a>

### Prefill pipeline

**Engine:** `qwen`. **Control:** `STRIX_PREFILL_PIPE`. **Default:** 255.

Apply the measured 255 bitmask for overlap, row loops, headless work and persistent row views.

- **Preconditions:** Admitted automatic CLI prefill only; MTP priming bits are not injected into declined MTP routes.
- **Automatic selection:** Unspecified value becomes 255 only after decoder admission; explicit values win.
- **Fallback notice:** Unsupported operator shapes retain the prior launcher without a general decline notice. Declined routes do not receive this wrapper default.
- **Exactness evidence:** Qualified profile-pair token IDs and terminal FP32 logits digests match; hold T, capacity and arithmetic fixed for operator comparisons.
- **Off switch:** STRIX_PREFILL_PIPE=0
- **Measured gain:** No isolated measurement

<a id="qwen-mtp-prime-rows"></a>

### Batched MTP predictor priming

**Engine:** `qwen`. **Control:** `STRIX_MTP_PRIME_ROWS`. **Default:** ON (`STRIX_MTP_PRIME_ROWS=0` disables). **Batch size:** `STRIX_MTP_PRIME_BATCH=64`, clamped to 8..128; `8` restores the original batch sizes. Both controls are cached; restart the process.

The tiled MTP prompt primes the predictor cache for each finished block in batches of up to the selected batch size per launch instead of one row at a time: token embedding, draft input fusion, draft attention HC mix, index-key/K/V projections, key norm/RoPE and the validated cache publish. The wider route reuses the original per-row bodies and eight-row HC/cache-projection tiles; its compiler/native bitwise validation is pending. Each row retains the same operation order; rows read the target hidden in place and the last row of each call keeps the one-row path.

- **Preconditions:** MTP route with a tiled prompt and the production draft chain (non-exact draft, Q4 input-projection copy, HC rows kernels on and persistent HC off, 16-byte aligned HC workspace). Other configurations keep the one-row loop.
- **Automatic selection:** Enabled when unset or exactly `1`; `0` disables (other explicit values retain the one-row path). Scratch uses P times the aligned per-row layout. If allocation fails, retry eight slots, then use the one-row loop. Decode/draft batch structs remain capped at eight.
- **Fallback notice:** None; the one-row loop is the fallback.
- **Exactness evidence (original eight-row route only):** Same binary, 262,144-token prompt: end-of-prompt state digest (target state, predictor KV/index rows, held row), terminal FP32 logits digest, generation lineage digest, generated tokens and MTP acceptance counters equal with the switch on and off. Rows are published in order, so a failing row stops the later ones as before.
- **Off switch:** STRIX_MTP_PRIME_ROWS=0 (restart the process)
- **Measured gain (original eight-row route only; no wider-batch timing claim):** MTP-route prompt at 262,144 tokens (YaRN f2, T8192, one node): 210.9–213.2 → 202.8–203.8 s, −8.1 to −10.0 s in three pairs; decode unchanged.

**Four output rows per wave in the priming input projection.** `STRIX_MTP_PRIME_PROJ_ROWS` (default `4`; `1` restores one output row per wave; cached, restart). The fused input projection of a priming batch (embedding plus the four hyper streams, Q4 copy) was bound by L1 input loads: with one wave per output row every row reloads the token inputs of each column group, one load per FMA (about 39 µs of the ~55 µs per primed row). With four rows per wave the inputs of a two-token group are loaded once per column group and each row runs its unchanged FMA chain, reduction tree and rounding, so the outputs are bitwise those of one row per wave. The draft (decode) path is unchanged.

- **Exactness evidence:** device test `strix-hip-mtp-draft-batch-tests` compares the prime-rows fusion with the one-token fusion bit for bit (2 to 64 rows, both roundings, run with `4` and with `1`); same binary, T2048, 4,096-token prompt: end-of-prompt state digest, terminal logits digest, lineage digest and tokens equal with `4` and `1`.
- **Measured gain:** same binary, one node, 32,768-token MTP prompt (T16384), ABBA: final-block priming 618–667 ms vs 934–947 ms with `1`, prompt 20.87–21.08 s vs 21.60–21.91 s (mean −0.78 s, about −3.6 %, two pairs); 16,384 tokens: final-block priming 313–321 ms vs 455 ms (prompt difference within noise). Tokens identical; decode unchanged.
- **Off switch:** `STRIX_MTP_PRIME_PROJ_ROWS=1` (restart)

<a id="spec-context-cost"></a>

### Context-aware verify pricing (speculative drafting)

**Engine:** every engine whose drafting uses the shared Arbiter with a fixed or calibrated cost model: CUDA Qwen dense spec arms ending in `d`, HIP Qwen dense (`--spec-costs calibrated|table`). **Control:** `--cost-kv online|off|KV` (one parser, `spec::set_context_cost`); HIP Qwen dense also `auto`. **Default:** `online` (CUDA); HIP Qwen dense `auto` (`hip_dense_cost_kv`): `online` for the table fallback (measured +10.4 % at 32K code), `off` for calibrated seeds, which are the walls at the prompt's own context (measured 0.0 % at 8K code, 32K code / think, short code / think).

Every verify row re-reads the K/V of the whole context, so a row's cost grows with the context while the seeded cost model was tabled at one context: at long context the Arbiter drafted too deep. `online` fits `V(r, L) = seed(r) + c + beta (r - 1) + kappa r L / 1024` from the engine's own verify walls (rows, context, wall of every pass; decayed ridge least squares, residuals clipped against the prediction, per-row slope kept non-negative), so the price follows this device, this kernel (a shared K/V row walk lowers `kappa` by itself) and the live context. Only the number of drafted rows changes; emitted tokens are the target's greedy tokens in every mode.

- **Preconditions:** fixed or calibrated cost model (`BlockConfig::fixed_costs`). Learned costs (DS4.1 copy drafting, Gemma 4 lookup, HIP `--spec-costs learned`) already price each window from its walls at its context bin: the fit is not applied there. GLM and MiniMax use their own window controller.
- **Automatic selection:** the context term prices a decision only where the walls identify it. At one context the walls give the per-row slope over the seeds, `beta + kappa L`; only the distance between the live context and the context the seed table stands for (its context bin; bin 0, below 2,048 positions, for a table seeded at every context) separates the K/V part from a seed-shape error, row-tile step or clock drift. The term is used while that identification's condition `(L - lo) / (L - hi)` is at most 1.5 (`ArbiterConfig::cost_fit_condition`), at the live context and at the fit's mean context: from 6,144 positions for a context-blind table. Below that the price is the seed table bit for bit, so a short context decides exactly as `off` (host replay of the short receipts: every decision identical). Regime rule: at 4-5K (condition about 1.8) the fitted `kappa` is bounded only within a factor 1.8 and the term lost on one content (code -0.75 %, one run per arm), so the limit holds the `off` plan on that whole regime and keeps the measured winning regimes (6.6K, 28K) open. An isolated stall (a wall off the prediction by more than half of it; the very first pass: by more than the prediction) is not folded into the fit, from the first folded pass on; a second one in a row is (clipped).
- **Inspection:** the cost line / `spec config` line prints `context cost online|off|fixed KV`; `strix-spec-stats` ends with `"cost_fit":{"mode":..,"c":..,"beta":..,"kappa":..,"weight":..,"kv":"open"|"closed","ctx":..,"skipped":..}`.
- **Off switch:** `--cost-kv off` (context-blind seeds, decisions a pure function of seeds and acceptance); `--cost-kv KV` = fixed `KV` ms per row per 1,024 positions under the same identification test (deterministic A/B).
- **Measured gain:** RTX PRO 6000 at a 600 W cap, CUDA Qwen 27B dense NVFP4, greedy, `online` vs `off`, separate loads, token ids identical in both arms: 28K code 121.4 -> 138.5 tok/s (+14.1 %), reasoning 130.8 -> 148.6 (+13.6 %), prose 101.3 -> 110.4 (+9.0 %) (400 tokens, one run per arm); 8K code 198.8 -> 203.9 (+2.6 %) (300 tokens, one run per arm); short context, four contents x 1,200 tokens, two runs per arm: decisions identical step by step, 335.8 -> 335.9, 263.5 -> 263.4, 167.9 -> 168.4, 140.5 -> 140.9 tok/s (mean +0.13 %, run-to-run 0.15-0.71 %). These runs used the previous decode attention kernels and predate the stall test. On the row-shared decode attention walk (final form, one run per arm, ids identical between the arms): 28K code x 400 177.2 -> 187.9 tok/s (+6.0 %, k 7.43 -> 5.40); 6.6K code x 300 230.6 -> 236.3 (+2.5 %, ids equal to the serial reference); 4-5K x 1,200 (prompts below 4,096, the term opened mid-run under the earlier limit 2): reasoning 177.0 -> 178.5 (+0.8 %), code 347.3 -> 344.7 (-0.75 %), prose 236.5 -> 246.9 (+4.4 %); with the limit 1.5 these runs stay below 6,144 positions and decide exactly as `off`. The walk lowers the per-row K/V cost the term corrects (fitted `kappa` 0.026 vs 0.060-0.070 ms per row per 1K positions), so its 28K gain is smaller than on the previous kernels. On CUDA the switch acts on the spec arms ending in `d` only (the app's default arm `new` uses learned costs). HIP Qwen dense: no change at 8K / 32K with calibrated seeds: default `auto` (`off` for calibrated seeds, `online` for the table fallback, +10.4 % at 32K code, one run per arm).

<a id="qwen-qsa-attend-batch"></a>

### QSA attend batching

**Engine:** `qwen`. **Control:** `STRIX_QSA_ATTEND_BATCH`. **Default:** 1.

Batch admitted group union/attend work.

- **Preconditions:** Complete 64-row pooled-key/BF16 QSA groups, compatible KV owners/geometry, default four-row tiles and supported scratch; pinned view slots are reused only after completion events.
- **Automatic selection:** Unspecified value becomes 1 only after decoder admission; explicit values win.
- **Fallback notice:** Unsupported operator shapes retain the prior launcher without a general decline notice. Declined routes do not receive this wrapper default.
- **Exactness evidence:** Qualified profile-pair token IDs and terminal FP32 logits digests match; hold T, capacity and arithmetic fixed for operator comparisons.
- **Off switch:** STRIX_QSA_ATTEND_BATCH=0
- **Measured gain:** No isolated measurement

<a id="qwen-qsa-score-park"></a>

### QSA score parking

**Engine:** `qwen`. **Control:** `STRIX_QSA_SCORE_PARK`. **Default:** 1.

Retain reusable score work for the admitted schedule.

- **Preconditions:** Prefill groups (at least 16 rows), supported pooled score buffers/group ownership and 16-byte aligned index query rows; windows/cohorts retain their route.
- **Automatic selection:** Unspecified value becomes 1 only after decoder admission; explicit values win.
- **Fallback notice:** Unsupported operator shapes retain the prior launcher without a general decline notice. Declined routes do not receive this wrapper default.
- **Exactness evidence:** Qualified profile-pair token IDs and terminal FP32 logits digests match; hold T, capacity and arithmetic fixed for operator comparisons.
- **Off switch:** STRIX_QSA_SCORE_PARK=0
- **Measured gain:** No isolated measurement

<a id="qwen-qsa-norm-group"></a>

### QSA grouped norm

**Engine:** `qwen`. **Control:** `STRIX_QSA_NORM_GROUP`. **Default:** 1.

Group compatible QSA normalization rows.

- **Preconditions:** Compatible grouped norm/RoPE geometry, weight types and owners; use a rotary table plus grouped normalization instead of three per-group launches.
- **Automatic selection:** Unspecified value becomes 1 only after decoder admission; explicit values win.
- **Fallback notice:** Unsupported operator shapes retain the prior launcher without a general decline notice. Declined routes do not receive this wrapper default.
- **Exactness evidence:** Qualified profile-pair token IDs and terminal FP32 logits digests match; hold T, capacity and arithmetic fixed for operator comparisons.
- **Off switch:** STRIX_QSA_NORM_GROUP=0
- **Measured gain:** No isolated measurement

<a id="qwen-qsa-index-rows"></a>

### QSA index rows

**Engine:** `qwen`. **Control:** `STRIX_QSA_INDEX_ROWS`. **Default:** 1.

Batch compatible index projection rows.

- **Preconditions:** BF16 input matrices in supported QSA prefill groups; batched index q/k projections retain the same chains and reduction trees.
- **Automatic selection:** Unspecified value becomes 1 only after decoder admission; explicit values win.
- **Fallback notice:** Unsupported operator shapes retain the prior launcher without a general decline notice. Declined routes do not receive this wrapper default.
- **Exactness evidence:** Qualified profile-pair token IDs and terminal FP32 logits digests match; hold T, capacity and arithmetic fixed for operator comparisons.
- **Off switch:** STRIX_QSA_INDEX_ROWS=0
- **Measured gain:** No isolated measurement

<a id="qwen-lm-head-cohort-lean"></a>

### Lean cohort head

**Engine:** `qwen`. **Control:** `STRIX_LM_HEAD_COHORT_LEAN`. **Default:** 1.

For an explicitly active multi-session head, split compatible 9-32-row cohorts into eight-row pieces using the lean head. The admitted plain CLI receipt includes this setting but has no active cohort.

- **Preconditions:** Admitted decoder environment; this injection does not enable active multi-session serving heads.
- **Automatic selection:** Unspecified value becomes 1 only after decoder admission; explicit values win.
- **Fallback notice:** Unsupported operator shapes retain the prior launcher without a general decline notice. Declined routes do not receive this wrapper default.
- **Exactness evidence:** Qualified profile-pair token IDs and terminal FP32 logits digests match; hold T, capacity and arithmetic fixed for operator comparisons.
- **Off switch:** STRIX_LM_HEAD_COHORT_LEAN=0
- **Measured gain:** No isolated measurement

<a id="qwen-lm-head-rows-lean"></a>

### Lean row head

**Engine:** `qwen`. **Control:** `STRIX_LM_HEAD_ROWS_LEAN`. **Default:** 2.

Use two logits per wave with fused greedy partials.

- **Preconditions:** Supported row-head shapes and unchanged reduction operand pairs.
- **Automatic selection:** Unspecified value becomes 2 only after decoder admission; explicit values win.
- **Fallback notice:** Unsupported operator shapes retain the prior launcher without a general decline notice. Declined routes do not receive this wrapper default.
- **Exactness evidence:** Qualified profile-pair token IDs and terminal FP32 logits digests match; hold T, capacity and arithmetic fixed for operator comparisons.
- **Off switch:** STRIX_LM_HEAD_ROWS_LEAN=0
- **Measured gain:** No isolated measurement

<a id="qwen-dispatch-fuse"></a>

### Dispatch fusion

**Engine:** `qwen`. **Control:** `STRIX_DISPATCH_FUSE`. **Default:** 1.

Combine eligible verification/row dispatch work.

- **Preconditions:** Admitted single-session tiled decoder, or the single-session MTP route (the documented MTP command: the group 3-4 --mtp* options, the window kernel organization and known-prefix window options, and no other route, low-level or --mtp* option, golden dump, metadata-only diagnostic, sampling, explicit n-gram mode, session or state import, recording, final-state validation or diagnostic control; qualified target and checkpoint), supported fused steps. The admitted resident server (HTTP and serving-prefix owners, outside the YaRN rotary route) takes it with its prefill organisation, together with `STRIX_LM_HEAD_ROWS_LEAN=2` and `STRIX_LM_HEAD_COHORT_LEAN=1`; a policy (JSON-constrained, penalized or logprobs) request keeps its MTP window under the folds the fuse selects (inject + norm, commit + combine). The explicit `STRIX_WINDOW_COMBINE_INJECT=1` fold still sends a policy request to its fallback.
- **Automatic selection:** Unspecified value becomes 1 after decoder admission, on the single-session MTP route (the startup notice then reports `Qwen MTP route: STRIX_DISPATCH_FUSE=1 (automatic; ...)`) or with the admitted serving organisation (`STRIX_SERVE_PREFILL_ORG=0` declines the whole organisation); explicit values win.
- **Fallback notice:** Unsupported operator shapes retain the prior launcher without a general decline notice. Declined routes do not receive this wrapper default.
- **Exactness evidence:** Qualified profile-pair token IDs and terminal FP32 logits digests match; hold T, capacity and arithmetic fixed for operator comparisons.
- **Off switch:** STRIX_DISPATCH_FUSE=0
- **Measured gain:** MTP decode on the documented MTP command, default vs STRIX_DISPATCH_FUSE=0, same binary: code 1K, R2, R8 and prose 1K, R2, R8 decode time -0.3 to -3.2 % (B/A 0.968 to 0.997); tokens identical

<a id="qwen-gsq"></a>

### GSQ compatibility and typed dense-A8 rounding

**Engine:** `qwen`. **Control:** `STRIX_QPF2K_DEFAULTS`. **Default:** ON.

Allow GSQ models to run while prefill defaults are enabled, filtering injected settings per model owner; typed dense-A8 sites retain their declared activation rounding and per-format scale/minimum accumulation order across R1, window and prefill sites.

- **Preconditions:** GSQ manifest and its separately selected numerical identity. Non-GSQ FP16 and PLE qualification does not qualify GSQ.
- **Automatic selection:** Detect GSQ gate tensors and suppress only injected defaults after each reader cache; no global environment mutation when owners alternate.
- **Fallback notice:** GSQ declines the new content-qualified auto route; normal serial/explicit GSQ execution continues. Forced incompatible controls retain validation errors.
- **Exactness evidence:** Host GSQ-first/ordinary-first reader tests check isolation; typed-site device gates check rounding. Host tests alone do not establish device equality.
- **Off switch:** STRIX_QPF2K_DEFAULTS=0 suppresses injection globally; explicit feature overrides retain GSQ admission checks.
- **Measured gain:** No isolated measurement
- **Implementation / evidence:** [Typed dense sites](../include/strix/hip_gsq_a8_groups.hpp), [GSQ tests](../tests/hip_gsq_typed_sites_tests.hip)

<a id="qwen-gdn-witness"></a>

### Opt-in GDN witness core

**Engine:** `qwen`. **Control:** `STRIX_QPF2K_GDN_PARTS`. **Default:** opt-in (bit 128 off; normal mask 55).

Use scratch state and a NaN witness to guard a faster core; replay the pinned exact kernel if the witness requires it.

- **Preconditions:** Eligible lean GDN core, bit 128 set, bit 64 excluded and scratch capacity; both launch modes retain the same per-block and whole-grid capacity admission.
- **Automatic selection:** Never selected by the defaults mask 55. Explicit PARTS bit 128 requests witness admission.
- **Fallback notice:** Failed scratch/shape admission retains the existing core; a set witness runs the pinned fallback from untouched state, otherwise scratch state is committed.
- **Exactness evidence:** Requires GDN byte/state checks and same-profile engine digests, including NaN cases; no defaults-on performance claim.
- **Off switch:** Clear bit 128; STRIX_QPF2K_GDN_PARTS=55 restores the normal parts mask
- **Measured gain:** No isolated measurement
- **Implementation / evidence:** [Witness launcher](../src/hip_gdn_launcher.hip)

<a id="qwen-qsa-score-rows"></a>

### QSA scorer row batching

**Engine:** `qwen`. **Control:** `STRIX_QPF2K_SCORE_ROWS`. **Default:** auto (32 rows above 4096 blocks, 16 otherwise).

Stage-batch the QSA scorer over more rows, reusing the loaded keys.

- **Preconditions:** Automatic decoder route (CLI), admitted tiled prefill; MTP/HTTP serving and cohorts keep it opt-in; not applied under GSQ.
- **Automatic selection:** The decoder injects the value only when unset; explicit values win; `STRIX_QPF2K_DEFAULTS=0` or `--baseline` disables all five.
- **Fallback notice:** `=0` disables only this item and keeps the tiled route; shapes outside the admission keep the previous kernel.
- **Exactness evidence:** Bitwise: 32K terminal FP32 logits and 4K digests identical with the item on and off; golden-code and prose gates equal the archived base.
- **Off switch:** STRIX_QPF2K_SCORE_ROWS=0 (16 rows)
- **Measured gain:** ~ -1.6 s at 262K together with PLE row batching (~-10 ms at 32K); combined five-item set -0.71 s (-3.2 %) at 32K vs all five off (interleaved, same build)
- **Implementation / evidence:** [defaults](../include/strix/qpf2k_defaults.hpp), [engine reference](getting-started/engine-reference.md)

<a id="qwen-ple-batch"></a>

### PLE row batching

**Engine:** `qwen`. **Control:** `STRIX_PREFILL_PLE_BATCH`. **Default:** 1.

Run the per-layer-embedding projection in 64-row groups; the wide lane recipe, layout and scratch admission still apply.

- **Preconditions:** Automatic decoder route (CLI), admitted tiled prefill; MTP/HTTP serving and cohorts keep it opt-in; not applied under GSQ.
- **Automatic selection:** The decoder injects the value only when unset; explicit values win; `STRIX_QPF2K_DEFAULTS=0` or `--baseline` disables all five.
- **Fallback notice:** `=0` disables only this item and keeps the tiled route; shapes outside the admission keep the previous kernel.
- **Exactness evidence:** Bitwise: 32K terminal FP32 logits and 4K digests identical with the item on and off; golden-code and prose gates equal the archived base.
- **Off switch:** STRIX_PREFILL_PLE_BATCH=0
- **Measured gain:** Included in the scorer figure above (-0.16 s raw kernel time at 262K); combined five-item set -0.71 s (-3.2 %) at 32K vs all five off (interleaved, same build)
- **Implementation / evidence:** [defaults](../include/strix/qpf2k_defaults.hpp), [engine reference](getting-started/engine-reference.md)

<a id="qwen-shared-pre"></a>

### Shared-expert operand preimage

**Engine:** `qwen`. **Control:** `STRIX_QPF2K_SHARED_PRE`. **Default:** 1.

Build the shared expert's FP16 operand once for gate/up and down; the existing tiled down admission and fallback apply.

- **Preconditions:** Automatic decoder route (CLI), admitted tiled prefill; MTP/HTTP serving and cohorts keep it opt-in; not applied under GSQ.
- **Automatic selection:** The decoder injects the value only when unset; explicit values win; `STRIX_QPF2K_DEFAULTS=0` or `--baseline` disables all five.
- **Fallback notice:** `=0` disables only this item and keeps the tiled route; shapes outside the admission keep the previous kernel.
- **Exactness evidence:** Bitwise: 32K terminal FP32 logits and 4K digests identical with the item on and off; golden-code and prose gates equal the archived base.
- **Off switch:** STRIX_QPF2K_SHARED_PRE=0
- **Measured gain:** ~-1 % TTFT at 32K; combined five-item set -0.71 s (-3.2 %) at 32K vs all five off (interleaved, same build)
- **Implementation / evidence:** [defaults](../include/strix/qpf2k_defaults.hpp), [engine reference](getting-started/engine-reference.md)

<a id="qwen-glu-pair"></a>

### Paired GLU store for the shared-expert preimage

**Engine:** `qwen` (shared policy `src/core/glu_pair.hpp`). **Control:** `STRIX_QPF2K_GLU_PAIR`. **Default:** 1.

When the shared-expert preimage is admitted, the tiled gate|up interleaves 16-output blocks of gate and up. Each lane then holds both operands of one (row, feature), and the epilogue writes the FP16 activation directly. Neither the FP32 gate|up image nor the activation pass is materialized. The activation pass shrinks to the shared gate's dot, which runs before the gate|up so the preimage stays cache-resident for its down. With the item off, the pre-kernel no longer writes the FP32 activation that has no reader.

- **Preconditions:** `STRIX_QPF2K_SHARED_PRE` admitted (its own preconditions apply), tiled gate|up admitted for the same rows, features a multiple of 16.
- **Fallback notice:** `=0` keeps the activation pre-kernel. `=2` forces form 0 for the paired kernel. Any failed check keeps the pre-kernel route.
- **Wave gate candidate:** `=3` uses the ordinary paired projection with one wave per scalar gate row and four rows
  per block. The eight virtual leaves per lane preserve the 256-leaf reduction tree. This form requires serial gate
  order. `=1` restores the block-per-row gate. Device identity and timing are pending.
- **Exactness evidence:** Bitwise: the shared-pre fixture (32..8192 rows, nine gate/up payload kinds including non-finite values, two streams) gives equal FP16 preimage, gate, outputs and overflow count on every route, plus an RNE oracle. Final logits are identical at 8K, 32K and 128K. The product is one `v_mul_f32`; without that, LLVM folds it with the FP16 cast into `v_fma_mixlo_f16` (1 ulp).
- **Off switch:** STRIX_QPF2K_GLU_PAIR=0
- **Measured gain:** Shared-expert kernels per 8K request 146.6 -> 128.0 ms (-18.6 ms), at 32K -68 ms (traced, one node). The request-level effect (-0.1 % at 8K, -0.5 % at 32K) is within clock noise.
- **Implementation / evidence:** [policy](../src/core/glu_pair.hpp), [tiled kernel](../src/hip_dense_f16_tiled.hpp)

<a id="qwen-moe-merge-commit"></a>

### MoE ordered merge + BF16 commit

**Engine:** `qwen`. **Control:** `STRIX_QPF2K_MOE_MC`. **Default:** 1 (mode 1; mode 2 needs an explicit value).

Merge expert outputs in a fixed order and commit BF16 rows in the same pass, behind the existing DA16/ROUTE=14 certificate.

- **Preconditions:** Automatic decoder route (CLI), admitted tiled prefill; MTP/HTTP serving and cohorts keep it opt-in; not applied under GSQ.
- **Automatic selection:** The decoder injects the value only when unset; explicit values win; `STRIX_QPF2K_DEFAULTS=0` or `--baseline` disables all five.
- **Fallback notice:** `=0` disables only this item and keeps the tiled route; shapes outside the admission keep the previous kernel.
- **Exactness evidence:** Bitwise: 32K terminal FP32 logits and 4K digests identical with the item on and off; golden-code and prose gates equal the archived base.
- **Off switch:** STRIX_QPF2K_MOE_MC=0
- **Measured gain:** ~-0.10 s at 32K; combined five-item set -0.71 s (-3.2 %) at 32K vs all five off (interleaved, same build)
- **Implementation / evidence:** [defaults](../include/strix/qpf2k_defaults.hpp), [engine reference](getting-started/engine-reference.md)

<a id="qwen-moe-header-reuse"></a>

### MoE gate/up header reuse

**Engine:** `qwen`. **Control:** `STRIX_QPF2K_MOE_HDR`. **Default:** 1.

Reuse loaded superblock headers between gate and up within the DA16 tune 80/82 path.

- **Preconditions:** Automatic decoder route (CLI), admitted tiled prefill; MTP/HTTP serving and cohorts keep it opt-in; not applied under GSQ.
- **Automatic selection:** The decoder injects the value only when unset; explicit values win; `STRIX_QPF2K_DEFAULTS=0` or `--baseline` disables all five.
- **Fallback notice:** `=0` disables only this item and keeps the tiled route; shapes outside the admission keep the previous kernel.
- **Exactness evidence:** Bitwise: 32K terminal FP32 logits and 4K digests identical with the item on and off; golden-code and prose gates equal the archived base.
- **Off switch:** STRIX_QPF2K_MOE_HDR=0
- **Measured gain:** ~-0.07 s at 32K; combined five-item set -0.71 s (-3.2 %) at 32K vs all five off (interleaved, same build)
- **Implementation / evidence:** [defaults](../include/strix/qpf2k_defaults.hpp), [engine reference](getting-started/engine-reference.md)

<a id="qwen-moe-xor-rows"></a>

### MoE XOR LDS rows (64-assignment tune)

**Engine:** `qwen`. **Control:** `STRIX_QPF2K_MOE_XOR64`. **Default:** 1.

When a chunk averages fewer than 96 assignments per expert (fewer than 4,915 rows for the shipped 512-expert, top-10 checkpoint) the routed experts use 64-assignment batches (tune 80) whose padded LDS stage (46 KB) fits two CTAs per WGP. With the item on, such chunks of at least 3,072 rows stage the same operands in XOR-permuted rows without padding (40 KB, three CTAs per WGP); operands, WMMAs and the K order of every output are unchanged.

- **Preconditions:** Automatic decoder route (CLI), admitted tiled prefill, DA16 chain, automatic MoE tune (no `STRIX_INTPREFILL_MOE_TUNE`), 64-assignment batches with at least 3,072 rows (3,072 to 4,914 rows for 512 experts, top-10); MTP/HTTP serving and cohorts keep it opt-in; not applied under GSQ.
- **Automatic selection:** The decoder injects the value only when unset; explicit values win; `STRIX_QPF2K_DEFAULTS=0` or `--baseline` disables it.
- **Fallback notice:** `=0` disables only this item and keeps the tiled route; below 3,072 rows (where the third CTA does not pay) and with 128-assignment batches the previous kernels run.
- **Exactness evidence:** Bitwise: routed-expert fixture (every written view, the CSR words and the certificate word, HDR on and off, certificate off, armed and unproven, non-finite inputs) identical with the item on and off on synthetic and real layers; 4K/32K terminal FP32 digests and plain-command tokens identical.
- **Off switch:** STRIX_QPF2K_MOE_XOR64=0
- **Measured gain:** routed call −2.6 % to −8.2 % at 3,072 to 4,864 rows (512 experts, top-10, real layers, ABBA); +1 % to +5 % at 1,024 to 2,048 rows (hence the threshold); no change at 8,192-row chunks.
- **Implementation / evidence:** [defaults](../include/strix/qpf2k_defaults.hpp), [engine reference](getting-started/engine-reference.md)

<a id="qwen-moe-da16-issue"></a>

### Uniform DA16 activation issue (expert down)

**Engine:** `qwen`. **Control:** `STRIX_QPF2K_MOE_DA16_ISSUE`. **Default:** automatic (on for the XOR-row tune 88).

The expert down kernel keeps two register stages of global loads in flight while the WMMA step runs. Each thread used to skip its two activation-image loads when its part lay past the end of the batch, which put the loads of every fetch in an exec-masked region behind a skip branch. With the item on, every thread issues both loads through the pointer the kernel already clamps to the first row of the batch, so a fetch is one straight block. Rows past the batch stage a copy of the first row instead of zeros; no store and no certificate check reads them. The barrier, the global loads, the K pipeline and the issue policy (`GroupedF16Issue`, `GroupedF16ActivationIssue`) live in the shared grouped F16 support, so another grouped body adopts the policy instead of copying the scheduler.

- **Preconditions:** DA16 expert down entries (base, certificate, BF16 route, one-byte route). The LDS-epilogue tier kernels, the tile-64 remainder and the P1 item keep the masked issue.
- **Automatic selection:** Unset selects the uniform issue for tune 88 (64-assignment batches with XOR rows: 3,072 to 4,914 rows per chunk for 512 experts, top-10) and the masked issue for tunes 80 and 82. `=1` selects it for every tune, `=0` for none.
- **Fallback notice:** The masked kernels are the previous kernels with unchanged machine code.
- **Exactness evidence:** Bitwise: routed-expert fixture (every written view, the CSR words and the certificate word; header reuse on and off; certificate off, armed and unproven; DA16 image poisoned before each run) identical with the item on and off on a real layer at 4,096 and 8,192 rows and on synthetic Q4_K/Q5_K x Q5_1/Q8_0 layers; 8K and 32K terminal FP32 logits and generated tokens identical with `=0`, unset and `=1`.
- **Off switch:** STRIX_QPF2K_MOE_DA16_ISSUE=0
- **Measured gain:** down phase -0.7 % at 3,072 rows, -1.2 % at 4,096 and -1.5 % at 4,864 (routed call -0.26 % to -0.39 %; real layer, ABBA, 30 repetitions). No repeatable change at 2,048 rows (tune 80) or at 6,144 and 8,192 rows (tune 82), so 8K and longer prompts in 8,192-row chunks are unaffected.
- **Not adopted:** making the wait before each stage exact as well (ordered prologue fetches plus a branch-free tail fetch; no `vmcnt(0)` left in the K loop) measured +1.1 % on the down phase at 8,192 rows and +2.2 % with full batches, and nothing beyond the uniform loads at 4,096 rows.
- **Implementation / evidence:** [shared scheduler](../src/moe_core/grouped_f16.hpp), [down body](../src/moe_core/hip_moe_da16_down_body.inc)

<a id="qwen-qsa-union-merge"></a>

### QSA attend-union merge

**Engine:** `qwen`. **Control:** `STRIX_QSA_UNION_MERGE`. **Default:** 1 (from 49,152 blocks; range form below).

Build the attend union by merging per-row selections instead of the range form; same (block, mask) pairs, order and token counts.

- **Preconditions:** Qwen QSA prefill from 49,152 blocks (about 196K tokens); below that the range form runs.
- **Automatic selection:** On when unset; explicit values win; `--baseline`, `STRIX_QPF2K_DEFAULTS=0` and the GSQ profile turn these long-context items off; `--print-effective-config` reports the requested value under `environment` and the resolved state under `long_context_items` (`enabled`, plus `suppression`: `baseline`, `gsq`, `STRIX_QPF2K_DEFAULTS=0`, `explicit-off`, or the excluded decode route such as `mtp`).
- **Fallback notice:** Below its threshold or outside the plain route, the previous exact form runs.
- **Exactness evidence:** Exact: union, score and decode fixtures byte-identical (score rows R16/R32/R64 to 262,144 blocks); at 262,143 tokens the 456-call QSA trace with these defaults is byte-identical to all levers off and the token matches; tokens identical at 32K/131K/262,080.
- **Off switch:** STRIX_QSA_UNION_MERGE=0
- **Measured gain:** union kernel -46 % at 75K blocks, -73 % at 262K blocks
- **Implementation / evidence:** [QSA launcher](../src/hip_indexed_attention_launcher.hip)

### Qwen exact BF16 router weights

`STRIX_QWEN_ROUTER_BF16=1` is an opt-in (default off; part of `STRIX_QWEN_ALLON`). At model load, every coefficient of each
F32 `ffn_gate_inp.weight` must have zero low 16 bits. This preserves signed zeros,
infinities and representable NaN payloads; any failing coefficient leaves that
entire tensor on F32. The immutable F32 tensor remains resident and unchanged.
An exact device BF16 copy is registered with the existing dense-copy registry;
an already registered, verified pack copy is reused. The existing FP32 chains,
comparison and tie order remain unchanged. Top-k selection remains a separate
launch: a last-block ticket would need cross-block publication, per-launch reset
and graph/concurrent-stream qualification before its cost and correctness could
be established.

Admission reserves two bytes per candidate coefficient in UMA and GTT, independently
of CLI, HTTP slots, MTP and YaRN extent (including 1M). At 512 experts, width 2560
and 48 layers, that is 125,829,120 bytes (120 MiB), plus one 65,536-byte host upload
buffer during setup. The pre-device census conservatively includes tensors later
declined or reused from a pack; actual owner inventory records only newly allocated
copies, with pack backing charged once. These bytes never receive F32 reclaim credit.
Inspection reports `qwen_router_bf16` policy and pending per-tensor validation;
run receipts report allocated bytes, copied, skipped and reused tensors.

Unsetting `STRIX_QWEN_ROUTER_BF16` restores F32 routing after restart, including routers
supplied by a dense pack. Baseline, `STRIX_QPF2K_DEFAULTS=0` and `STRIX_Q6P=0` also
disable this policy. CPU checks cover exactness, resolver policy and admission;
`strix-hip-qwen-router-bf16-tests` compares complete logits, selected IDs/weights
and untouched arena bytes at R=1/2/4/8, including ties and nonfinite coefficients.
Device and complete-workload gates remain to be run; no measured speed gain is claimed.

<a id="qwen-qsa-decode-pool"></a>

### QSA persistent pooled decode keys

**Engine:** `qwen`. **Control:** `STRIX_QSA_DECODE_POOL`. **Default:** 1 (plain append-only serial decode).

Keep pooled keys across decode steps instead of rebuilding them. Serial decode stores only
BF16 upper halves (`uint16_t`) by default; the pool kernel already rounds each key to BF16.
The scorer widens with `uint32_t(key) << 16` before the same FP32 products, 128-feature
tree, ordered ReLU head sum and division. No FP32 key copy is retained. Prefill pools keep
their existing storage behavior. `STRIX_QSA_DECODE_POOL_CHECK=1` re-derives scores from raw
keys with `block_score_kernel` and compares every score bitwise in either format.

`STRIX_QSA_DECODE_POOL_BF16=0` restores FP32 pool storage. The BF16 policy is off under
`--baseline`, GSQ and `STRIX_QPF2K_DEFAULTS=0`; those policies also disable the serial pool
route. `STRIX_QSA_DECODE_POOL=0` disables that route independently. Requested format
settings appear in `--print-effective-config`.

The storage fixture `strix-hip-qsa-decode-pool-bf16-tests` shares the production scorer and
checks BF16 against FP32 at counts spanning 1..262144 blocks, including wave and grid
boundaries. Its TIME section reports interleaved median milliseconds for both formats at
65536 / 131072 / 262144 blocks (262144: 0.777 ms FP32, 0.447 ms BF16). On the full model at 131,072 tokens
`STRIX_QSA_DECODE_POOL_CHECK=1` compared 11,011,140 scores with 0 differences in both formats, with the same
selections and tokens; with explicit YaRN at 32,768 and 131,072 tokens also 0 differences. The 262K decode step
is unchanged (51.38 vs 51.34 ms/step, same tokens): BF16 halves the pool's key memory, not the step time. The
evidence below was measured with FP32 pools.

- **Preconditions:** Plain append-only serial decode on the CLI route (not MTP, HTTP, prompt lookup, prefix round trip, the prefix state cache, serving prefixes or graphs). The pool's device memory is charged in admission and reported as `qsa_decode_pool_bytes`, with `qsa_decode_pool_key_bytes` (2 or 4). For B = floor(C / 4), the bytes are 12 x B x 128 x key_bytes + max(ceil(B / 4), 16384) x 4. Default BF16 totals at C = 262144 / 524288 / 1048576 are 201392128 / 402784256 / 805568512 bytes, including the maxima row.
- **Automatic selection:** On when unset; explicit values win; `--baseline`, `STRIX_QPF2K_DEFAULTS=0` and the GSQ profile turn these long-context items off; `--print-effective-config` reports the requested value under `environment` and the resolved state under `long_context_items` (`enabled`, plus `suppression`: `baseline`, `gsq`, `STRIX_QPF2K_DEFAULTS=0`, `explicit-off`, or the excluded decode route such as `mtp`).
- **Fallback notice:** Below its threshold or outside the plain route, the previous exact form runs.
- **Exactness evidence:** Exact: union, score and decode fixtures byte-identical (score rows R16/R32/R64 to 262,144 blocks); at 262,143 tokens the 456-call QSA trace with these defaults is byte-identical to all levers off and the token matches; tokens identical at 32K/131K/262,080.
- **Off switch:** STRIX_QSA_DECODE_POOL=0
- **Measured gain:** plain serial CLI decode at 262K 75.7 to 53.0 ms/step (-30 %), at 131K -14.7 % (measured with decode selection also on; the separate MTP committed key service is measured [below](#qwen-qsa-mtp-pool))
- **Implementation / evidence:** [QSA launcher](../src/hip_indexed_attention_launcher.hip)

<a id="qwen-plain-decode-step"></a>

### Plain decode step: grouped QSA attention, fused selection maxima, two-launch MoE glue, slot merge in the A8 down launch

**Engine:** `qwen`. **Controls:** `STRIX_QSA_DECODE_ATTN_V2`, `STRIX_QSA_DECODE_VALUE_V2`, `STRIX_QSA_DECODE_FUSED_MAXIMA`, `STRIX_MOE_R1_GLUE_FUSE`, `STRIX_MOE_R1_TAIL_FOLD`. **Default:** 1 each.

Four exact changes to the one-row (plain, non-MTP) decode step, each with its own switch:

- `STRIX_QSA_DECODE_ATTN_V2`: the QSA attention score runs the draft step's grouped form (four query heads of one KV head
  share each K row, one wave per 16 slots) instead of one 256-thread workgroup per (head, slot). Every product and
  addition is operand-pinned to `attention_score_kernel`'s tree. Graph decode uses the same score body with a
  fixed grid, a live count read from the graph position, and the graph arithmetic status.
- `STRIX_QSA_DECODE_VALUE_V2`: after the same softmax, value/gate runs the draft step's two-launch value kernel (four
  query heads per value load, eight feature slices) instead of one workgroup per head; the same ascending-slot fma
  chain per (head, feature) and the same BF16 epilogue.
- `STRIX_QSA_DECODE_FUSED_MAXIMA`: the pooled indexer scorer also writes the 4-block group maxima the selection reads
  (the same `fmaxf` expression over the stored scores), so the separate maxima launch is gone.
- `STRIX_MOE_R1_GLUE_FUSE`: the routed experts step with A8 down runs its glue in two launches instead of nine (one CTA
  clears the accumulation, checks routes and weights and quantizes; one CTA merges, scans for non-finite values,
  commits and publishes the first-error record), with the same per-element work and status semantics. The float
  slot-parallel Q5_1 down writes the same slot-major raw dots, so the same two glue launches serve it (five fewer
  launches per layer); the in-launch tail fold below stays A8-only (`moe_slot_merge::serial_glue_plan`).
- `STRIX_MOE_R1_TAIL_FOLD` (needs the glue fuse): the second glue launch goes away; the A8 down launch merges its own
  slot partials. Per 64-row output tile the last slot block to arrive (an atomic ticket after a device fence) runs the
  incumbent merge for its rows: +0 seed, slots in index order, the same `v_fmac` operand roles, the same commit
  threshold; the last tile commits, sets status bit 8 and merges the first-error record, then clears the tickets.
  Contract `include/strix/moe_slot_merge.hpp`; 48 fewer launches per Qwen MoE token.

- **Preconditions:** Plain one-row decode (CLI serial route, either rope route), BF16 KV, head_dim 256, a multiple of four query heads per KV head. QSA grouped value/gate requires eager execution. The fused maxima need the serial decode pool's own scores with the maxima selection (`STRIX_QSA_DECODE_SELECT`) and are declined under `STRIX_QSA_DECODE_POOL_CHECK=1`. The MoE glue needs the A8 down profile with deferred MoE status.
- **Automatic selection:** On when unset; `=0`, `--baseline`, `STRIX_BASELINE=1` and `STRIX_QPF2K_DEFAULTS=0` turn each off; GSQ checkpoints keep the three QSA items off. All four are allowed on the explicit YaRN route.
- **Fallback notice:** Unadmitted shapes and routes run the previous kernels without a notice.
- **Exactness evidence:** Byte-identical by construction and fixture: `strix-hip-qsa-window-attn-v2-tests` (score, probabilities and value/gate output vs `attention_score_kernel` + `attention_softmax_kernel` + `attention_output_kernel`, NaN keys and queries), `strix-hip-qsa-decode-pool-bf16-tests` (scores and group maxima vs the scorer plus `row_maxima_kernel`, 1..262,144 blocks, non-finite keys, canaries), `strix-hip-q4k-a8-probe-tests` (serial prologue vs clear + route checks + quantizer for every error class) and `strix-hip-moe-r1-glue-tail-tests` (tail vs merge, finite scan, commit and publication: sticky status, +-inf, NaN payloads, BF16 overflow, invalid route, preset record). Full model: a 2,304-token prompt (576 complete blocks, above the 512-block selection) and a 32,768-token prompt (64 steps) give byte-identical full FP32 logits for every decode step ON vs OFF vs ON, tokens identical at 1K and 32K.
- **Off switch:** STRIX_QSA_DECODE_ATTN_V2=0, STRIX_QSA_DECODE_VALUE_V2=0, STRIX_QSA_DECODE_FUSED_MAXIMA=0, STRIX_MOE_R1_GLUE_FUSE=0, STRIX_MOE_R1_TAIL_FOLD=0 (the two-launch glue)
- **Measured gain:** plain decode, prose prompt, 256 tokens, ON vs all four switches off, interleaved ABAB on one node: 1K 43.95 -> 41.59 ms/step (-5.4 %), 32K 46.75 -> 43.92 ms/step (-6.1 %), 262K (explicit YaRN factor 2, default prefill, 128 tokens) 49.46 -> 45.91 ms/step (-7.2 %, 20.2 -> 21.8 tok/s); tokens identical in every pair
- **Implementation / evidence:** [QSA launcher](../src/hip_indexed_attention_launcher.hip), [pooled scorer](../src/hip_qsa_pooled_score.inc), [MoE experts launcher](../src/hip_moe_experts_launcher.hip), [A8 probe](../src/hip_moe_q4k_a8_probe.hip)

<a id="moe-r1-one-row-ahead"></a>
### Shared R1 MoE: one-row tail chunk ahead

**Engines:** every model on the shared microscaled R1 HIP decode (Inkling 2 Mini NVFP4 / MXFP8). **Control:** `STRIX_MOE_R1_ONE_ROW_AHEAD`. **Default:** 1.

The one-row HIP gate_up and paired down_combine kernels loaded each wave's tail chunk only after the full chunks were decoded. The ahead forms issue it with the first full chunk and keep the incumbent NVFP4 per-row decode order, so every FMA, shuffle and combine is unchanged. The paired one-row down issues its weight loads before the tail staging (deferred staging: one staging barrier per wave, after the first loads).

- **Exactness evidence:** bitwise; the `microscaled_r1_hip` fixture compares the ahead gate_up with the incumbent kernel and the paired down with `down_combine` (digests and memcmp). Scratch 0, no spills.
- **Off switch:** `STRIX_MOE_R1_ONE_ROW_AHEAD=0` (the previous kernels)
- **Measured gain (kernel only):** gfx1151 `microscaled_r1_hip --bench-one-row` (2304/1152, top-8, uniform): NVFP4 gate+down 0.2095 / 0.2110 -> 0.2009 / 0.2018 ms per launch, down 0.0746 / 0.0780 -> 0.0722 / 0.0731 ms; MXFP8 flat. No served claim yet.
- **Implementation:** [microscaled_r1.hpp](../src/moe_core/microscaled_r1.hpp)

<a id="qwen27-hip-decode-step"></a>

### Qwen 27B HIP: decode launch fusion, one IU4 sweep for 16-row windows, EXACT 64-row prefill windows

**Engine:** `qwen` (27B dense, HIP). **Controls:** `STRIX_DECODE_FUSE`, `STRIX_IU4_ONE_SWEEP`, `--wide-exact N` (decode
app), `--prefill-rows N --prefill-exact` (spec app). **Default:** 1 each; the spec app takes 64-row EXACT prefill windows,
the decode app keeps 16-row windows unless `--wide-exact N`, the pair app keeps `--wide N` on the FAST class.

- `STRIX_DECODE_FUSE`: each residual add folds into the next RMS norm, and for windows of <= 16 rows the norms and the
  SiLU pass store the prepared FP16 rows of the next IU4 projections (one prepare per input instead of one per
  projection); projections of the same prepared rows run as one launch (`include/strix/decode_projection_group.hpp`).
  The two-device tensor-parallel pass uses the same switch: the residual adds fold into the norms and the norms store
  the prepared rows its IU4 column shares read.
- `STRIX_IU4_ONE_SWEEP`: scalar-activation windows of 9..16 rows read the IU4 weights once (one 16-row sweep,
  `include/strix/decode_weight_sweep.hpp`) instead of two 8-row sweeps; rows <= 8 are unaffected.
- EXACT wide prefill windows: the 16-row arithmetic over 64-row windows; the IU4 dense projections take one row-block
  grid launch per window (`src/core/dense_iu4_rows.hpp`: the 8-row blocks of a column block share its weight slice
  through the cache), GDN and attention keep their exact kernels. Only when every large dense projection the engine
  loads is IU4 (`qwen35::resolve_prefill_rows`); a Q8_0 / BF16 file resolves to 16-row windows with a notice until it
  has its own identity and timing ticket.

- **Preconditions:** Qwen 27B dense on the HIP engine; IU4 dense projections for the wide windows and the prepared rows.
- **Fallback notice:** The engine prints `prefill windows: N -> 16 rows` when a non-IU4 projection declines the wide form.
- **Exactness evidence:** Same arithmetic, same bits by construction. Qwen 27B IU4: 2,048-token prefill last-row logits
  bitwise (`--wide 16` vs `--wide-exact 64`, 4 decoded ids equal); speculative decode ids equal to plain decode over
  1,200 tokens; plain decode ids equal to main over 128 tokens; GDN rollback replay device test PASS.
- **Off switch:** STRIX_DECODE_FUSE=0, STRIX_IU4_ONE_SWEEP=0; `--prefill-rows 16` (spec app) for 16-row prefill windows.
- **Measured gain:** One Strix Halo node, Qwen 27B IU4, one ticket per row, not a speed claim: prefill 2,048 tokens,
  decode app `--wide 16` 132.5 / 132.5 tok/s vs `--wide-exact 64` 189.6 / 188.7 tok/s (cold / warm; the wide arm ran at
  the lower clock); plain decode 128 tokens 71.47 vs 70.26 ms/token (one pair per ticket).
- **Implementation / evidence:** [engine](../src/qwen35/hip/engine.hip), [IU4 dense core](../src/core/dense_linear_iu4.hpp),
  [row-block grid](../src/core/dense_iu4_rows.hpp), [options](../include/strix/qwen35/hip_engine.hpp)

<a id="qwen27-hip-loop-lora-group"></a>

### Qwen 27B HIP looped decode: grouped LoRA A projections

**Engine:** `qwen` (27B dense, HIP, `--loop N` with a depth adapter). **Control:** `STRIX_LOOP_LORA_GROUP`.
**Default:** 1.

Three adapter sites of a layer read the same rows, the layer's input norm: the GDN projections qkv, b and a, or the
attention projections q, k and v. Each site adds `B (A x)` to its own output. A one-row window (a decode step) runs the
three A matrices as one stacked projection of that input and each B on its slice of the result, so the layer visit
issues one A launch instead of three. The plan, the stacked matrix and the admission rule are shared host code
(`include/strix/core/loop_lora_group.hpp`); the engine uploads the stacked rows once and binds its dense family.

- **Preconditions:** A changed loop depth and at least two adapter sites with the same input norm and width.
  One-row windows group by default. Wider windows require explicit `STRIX_LOOP_LORA_GROUP=1` and space
  for the stacked projection and a contiguous member slice. Each B reads its own packed rows.
- **Fallback notice:** None. The site-by-site form computes the same values.
- **Exactness evidence:** The dense family computes each output row from that row's weights and the shared input, so a
  stacked row holds the value of the single projection. `strix-loop-lora-group-tests` compares both forms bit for bit
  in the family's summation order on the host. Device identity against `STRIX_LOOP_LORA_GROUP=0` (ids, logits and
  per-pass state) is pending.
- **Off switch:** STRIX_LOOP_LORA_GROUP=0 (one allocation and one A launch per site, as before).
- **Measured gain:** None measured. The launch count drops by two per adapter layer visit.
- **Implementation / evidence:** [plan](../include/strix/core/loop_lora_group.hpp),
  [engine](../src/qwen35/hip/engine_decode.hip), [test](../tests/loop_lora_group_tests.cpp)

<a id="qwen27-hip-fast-window"></a>

### Qwen 27B HIP: FAST and TURBO prefill with the 512-row window inside the gated bands

**Engine:** `qwen` (27B dense, HIP decode app `strix-hip-qwen35-decode`). **Control:** `--profile fast|turbo`
(default product profile FAST). **Default:** ON in FAST and TURBO on 64..2,048, 2,049..8,192 and 8,193..24,576 prompt tokens.

The 512-row IU4 window (`--wide 512`, A4W4 off) is the FAST/TURBO prefill route when the shared regime ledger
(`sp::RegimeGate` rows, quality per prompt band) and the shared band receipts (`LadderRow::band_bound`, timing per band,
bound by `bind_band_receipts` to the run's own reference and re-bound until the ladder chain settles) both cover the
run: gfx1151, one rank, one lane, the IU4 g64 pack, a known execution and a prompt of 64..24,576
tokens (lower edges timed on the previous integration head: ties at 4 and 16 tokens, wins from 64; 2,049, 4,096 and 8,193 win
x3.4, x4.0 and x5.1). The [ladder inventory](band-edges.md) records the original intervals and measured floors. Other prompts use the 64-row EXACT windows. The A4W4 48-63 layer table failed the same
per-class gate and stays pending. `--dump-logits --dump-window` without `--wide` now dumps the last window of the route
the profile resolves (the gate's default arm); `--dump-logits` alone keeps its one-row reference path. Windows wider
than the decode window read back the one argmax the engine returns for them (the all-rows head; fixes a
`hipMemcpyAsync ... invalid argument` on `--wide N --dump-window`).

| Engine | Device | Status |
|---|---|---|
| qwen 27B dense, HIP decode app | gfx1151, one rank, one lane, IU4 g64 | ON in FAST/TURBO on 64..24,576 prompt tokens (three timed bands) |
| qwen 27B dense, HIP spec / pair apps, TP | gfx1151 | previous route (not gated on that execution) |
| qwen 27B dense, CUDA | any | not applicable (own windows) |
| other engines | any | not applicable |

- **Preconditions:** Qwen 27B dense IU4 g64 pack on one gfx1151 device, one rank, one lane, prompt inside a timed and gated band (64..24,576 tokens).
- **Exactness evidence:** Bit-changing (FAST class). Per-class gate v2 PASS in every class of every band (KL <= 0.00008,
  top-1 >= 0.996, |dNLL| <= 0.0008 against EXACT `--wide-exact 512`, one-ulp null); the default's dumps are bitwise the
  gated window arm (6 cases, 2,048 and 8,192 tokens); EXACT reference bits equal across the two nodes.
- **Off switch:** `--profile exact`, an explicit `--wide N` / `--wide-exact N`, or `--rows N`.
- **Measured gain:** One Strix Halo node, `--no-mtp --gen 1`, prompt seconds EXACT 64 rows -> 512-row window: 2,048
  tokens 10.27 -> 2.99 s (3.43x), 8,192 tokens 67.60 -> 12.93 s (5.23x), 24,576 tokens 534.39 -> 45.43 s (11.8x).
  Timed points are the band tops only, with MTP off: the lower part of each band (1-2,047, 2,049-8,191,
  8,193-24,575) and runs with MTP on are covered by the gate classes, not by a timing receipt.
- **Implementation / evidence:** [profile rows](../include/strix/profiles/qwen_dense_hip.hpp),
  [shared band receipts](../include/strix/engine_profile.hpp), [prefill windows](../include/strix/qwen35/prefill_windows.hpp),
  [model page](models/qwen3.8-27b/README.md#fast-prefill-window-hip-decode-and-speculative-apps)

<a id="qwen27-hip-decode-attn-row-share"></a>

### Qwen 27B HIP: decode attention walks the K/V cache once per kv head for several rows

**Engine:** `qwen` (27B dense, HIP). **Control:** `STRIX_DECODE_ATTN_ROW_SHARE` (default 1). **Home:** shared
(`src/attn_core/dense_decode.hpp` kernels, `include/strix/attn_row_share.hpp` plan and measured tables).

- One block walks the K/V prefix of a kv head once for P (row, q head) pairs and applies U positions per step; per pair
  the arithmetic is main's, in main's order. A measured table picks (P, U) by walk length band and row count.
- The table is keyed by device (architecture without feature suffix, the multiprocessor count the runtime reports) and
  head shape (group, kv heads, head dim). Only gfx1151 with 20 multiprocessors (40 CUs), group 6 x 4 kv heads, Dim 256
  has a table today; any other device or shape, rows past 16, and the off switch run the main schedule.
- `--baseline` does not turn it off, and the Qwen HIP apps have no `--print-effective-config`; the switch is recorded
  in the environment registry at its first read, like `STRIX_DECODE_FUSE`.

- **Preconditions:** Qwen 27B dense on the HIP engine (24 q / 4 kv heads, Dim 256) on a device with a table.
- **Fallback:** the main schedule (main's kernel, same instructions), silently: the plan is a pure schedule choice.
- **Exactness evidence:** EXACT, bitwise. The per-position update is one copy with no contraction under
  `#pragma clang fp contract(off)`, so the engine flag (`-ffp-contract=off`) and the HIP default compile every form to
  the same instructions, and main's kernel to main's instructions. Device test against main's kernel as the engine
  builds it, compiled with both flag sets: 111 cases (rows 1-17, 64; lengths 1 to 131072; two more head shapes;
  ungated) x 6 forms, every one bitwise, one output digest for both builds. Qwen 27B IU4: decode ids identical with the
  switch on, off and on main, plain and speculative, 8K and 32K contexts (3 pairs each).
- **Off switch:** STRIX_DECODE_ATTN_ROW_SHARE=0.
- **Measured gain:** One Strix Halo node, Qwen 27B IU4, EXACT decode, synthetic-filled contexts, one model load per
  arm, 3 pairs (on / off ms per token): 8K plain 76.3 / 78.2; 8K speculative code 32.4 / 34.1, think 26.75 / 27.37;
  32K plain 93.6 / 101.7; 32K speculative code 56.0 / 62.2, think 40.35 / 49.3 (the controller takes larger verify
  windows when they are cheaper: E 3.00 -> 3.50 code, 4.20 -> 4.85 think). Kernel-only (cache flushed), 16-row
  window at 32K: 21.7 -> 7.6 ms per layer.
- **Implementation / evidence:** [kernels](../src/attn_core/dense_decode.hpp),
  [plan and tables](../include/strix/attn_row_share.hpp), [device test](../tests/hip_dense_decode_rows_tests.hip),
  [source-form test](../tests/dense_decode_exact_form_tests.py)

<a id="qwen-lever-ext"></a>

### Qwen decode capability extensions / Extensiones de la capacidad de decode Qwen

**Control:** `STRIX_QWEN_LEVER_EXT` (read once at startup, CLI and server alike). **Default:** ON (unset = `all`,
applied wherever the capability set applies). **OFF:** `STRIX_QWEN_LEVER_EXT=0` (tester switch; a comma list
`hc-q8-inject,hc-lane-proj,moe-wave-rows` selects single levers; anything else is a startup refusal).

Three EXACT levers, each bitwise its incumbent path:
- `hc-q8-inject`: the typed HC projections also take a Q8_0 injection tensor (Qwen4 packs), which unlocks the typed,
  Q8-output and lane-chain HC levers on those packs.
- `hc-lane-proj`: HC down/inject projections as one ascending lane chain per output (HC width % 256).
- `moe-wave-rows`: routed experts with one wave per output row (the 256 virtual leaves and tree of the block GEMV),
  all top_k slots in three launches. Aligned Q4_K gate/up on the single-row wave uses two launches by pairing the
  projections and computing the FP32 activation before writing the slot. The down chain sums the slots from +0
  in the incumbent order. Packs outside
  gate/up {Q4_K, Q5_K, Q8_0} and down {Q5_1, Q8_0, Q5_K} keep the incumbent launches. With the A8 set the MoE
  workspace is the max of both layouts.

`STRIX_HC_LOADS_AHEAD=1` selects loads ahead for standalone HIP normalization and lane-chain output at
admitted widths. It defaults to 0. Keep it at 0 and set `STRIX_HC_INJECT_NORM_AHEAD=1` to isolate the
experimental folded inject + normalization schedule for one-row and window launches. The latter switch
defaults to 0 and requires a process restart. Widths beyond eight features per thread retain the original
schedule. Device identity and performance remain unverified for this variant.

`STRIX_HC_C1_INJECT_NORM` (default 1, exact schedule, same tokens on the device identity receipt; `=0` restores the
separate steps) lets the one-row eager
loops hand an HC inject step and the HC mix that reads its streams to the backend as one pair
(`include/strix/step_fold.hpp`). HIP runs the existing inject + normalization kernel of the window fold at one row (its
width a trait of the shared HC geometry list, so Qwen4 and Flash-Next both bind),
then the incumbent split-K projection and output with the normalization already stored: one launch fewer per
admitted site (80 per Qwen4 token), same expressions and order. Captured, persistent (`STRIX_HC_PERSISTENT=1`),
deferred-norm, distinct-stream-storage and telemetry-observed dispatch keep the separate launches.
`STRIX_QPF2K_MOE_FUSED_INJECT` (PF-2; default 1, exact schedule, identical tokens on the device receipt; `=0`
restores the standalone routed merge) arms the grouped full-T K-quant prompt MoE step so its top-k routed merge is
formed by the consumer: the folded HC inject prologue (merge + shared add + HC inject + inverse RMS in one launch)
or, where no such fold runs, the combine (merge + shared add), so the routed rows are never written and read back
(`include/strix/moe_routed_merge.hpp`). An observed or multi-reader routed step, a multi-pass step, the exact
chain and unadmitted geometries keep the earlier step and record a `strix-decline/v1` line.

`STRIX_HIP_MOE_SCATTER_REDUCE=1` opts the HIP wave-row gate/up and down launches into a 256-leaf
scatter reduction where they use the virtual block tree. Restart with the switch unset or `=0` to restore
the default. The schedule requests 12 lane exchanges instead of 40 and preserves ordered addition pairs.
Native instruction counts, NaN payload identity and workload performance remain unverified.

`STRIX_MOE_WAVE_AHEAD` (default on; exact) selects the shared loads-ahead trait for admitted Q4_K and Q5_1 wave rows
in decode and grouped verification and for the Q5_1 slot-parallel raw dots of the A8 gate/up route (whole 256-feature
chunks): a wave issues the packed codes, scales and activations of several chunks before the first FMA, then applies
them in the incumbent order with the incumbent expressions, so the bits are the chunk loop's. `=0`, the baseline or
`STRIX_QPF2K_DEFAULTS=0` restore the one-chunk loops. Evidence for the wave and exact rows on an earlier integration
tip (Qwen4 35B-A3B Q4_K EXACT, one Strix node, 256 tokens, ABAB): logits and ids equal with the switch on and off; decode 6634 / 6602 ms ->
6356 / 6338 ms; one MTP pair 5590 -> 5073 ms.

With loads-ahead enabled, `STRIX_MOE_WAVE_FUSED_AHEAD=1` pairs Q4_K gate and up loads in groups of up to
four 256-feature chunks and fuses activation. This HIP decode experiment requires one row per wave, whole
chunks and no Dot2 or H32 staging. Unset or `0` keeps separate activation with loads-ahead. Device identity,
register use and spills remain unverified.

With loads-ahead enabled, `STRIX_MOE_WAVE_KQUANT_AHEAD=1` also issues two chunks at a time for HIP decode
wave rows using Q5_K, Q8_0 or plain IQ4_NL gate/up and down, and Q6_K down. Only single-row waves with
whole 256-feature chunks and no Dot2 or H32 staging qualify. Unset or `0` keeps the original loops for
these formats. This schedule preserves the source accumulation order. Device bit identity, register use,
spills and timing remain unverified.

`STRIX_MOE_WAVE_LAUNCH_FOLD=1` skips one asynchronous clear per ordinary HIP wave-row decode layer.
Down writes every valid output from a zero seed. The single validation block initializes local status
before checking routes, or the launcher reuses validated producer status. Commit and status reporting
are unchanged. Unset or `0` retains the clear. Device identity and timing are pending.

`STRIX_MOE_GROUPED_K_DOWN=1` selects an experimental HIP Q5_K or Q6_K down schedule for FP32 wave rows
and the exact down fallback of an already admitted A8 gate/up launch. With 2–8 slots, whole 256-feature
chunks and no Dot2 or H32 staging, one block computes one output with one wave per slot. Each wave reads
two chunks ahead in a group. The block combines FP32 dots in ascending slot order. Unset or `0` keeps
the incumbent schedule. Pack admission is unchanged. Device bit identity and speed remain unverified.

The exact grouped routed experts (the full-T EXACT prompt step and the serial-chain window rows) run the tile trait
of the grouped projection by default (`STRIX_MOE_EXACT_TILE`, `=0` restores the wave form). The exact dot keeps its
256 leaves and fixed tree; the tree's depth-first leaf order is bitrev8 of the leaf index, so one thread walks a
whole dot (leaves in that order, a binary counter merging left + right) and a block owns 64 pairs x 64 outputs of
one expert with operands staged in LDS in the walk's order. Every FMA and add keeps its operands and order, so the
bits are the wave form's. It runs for hidden and intermediate widths of 512, 1024 or 2048 when the step averages at
least 32 (row, slot) pairs per expert; decode windows keep the wave form. Measured (one Strix node, Qwen4 35B-A3B
geometry, 8192 rows, Q4_K gate/up, Q4_K / Q5_K / Q6_K down, every output byte equal to the serial row loop): 105-121
ms per MoE layer against 261-275 ms for the wave form; 1024 rows: 18-20 against 42-44 ms; 256 rows: equal. Qwen4
35B-A3B UD-Q4_K_XL EXACT 8K prefill, same node, ABBA: 21269 / 22339 ms -> 16572 / 16752 ms with identical logits
and ids; the off switch gives 22416 ms and the same logits; EXACT C1 MTP decode is unchanged (5.30-5.36 s, same ids).

The tile trait stages 64 operand positions per slab for every leaf length M (64 / M depth-first leaves; an in-slab
tree of log2(64 / M) levels and a binary counter over the remaining levels) by default
(`STRIX_MOE_EXACT_TILE_SLAB64`, `=0` restores 8-leaf slabs). Any split of the depth-first walk adds the same operands
in the same order, so the bits are unchanged; the M = 2 down projection stages 8 slabs per tile instead of 32 (16
instead of 64 barriers) and every quarter of the block decodes weights. M = 8 is the same kernel either way. Measured
(one Strix node, 8192 rows, Q4_K gate/up, Q4_K / Q5_K / Q6_K down, every output byte equal to the serial row loop,
ABAB): 95-101 ms per MoE layer against 101-109 ms with 8-leaf slabs.

The prompt-tile HC projection (the staged form's down role, Q8_0 down, prompt rows with one uniform row pitch) runs
as a register-tiled trait by default (`STRIX_HC_ROWS_TILE`, `=0` keeps the staged form for both roles): a block owns
64 rows x 128 low-rank outputs and each thread 8 x 8 chains, with 32-feature slabs of activations and decoded Q8_0
coefficients staged in LDS. Each chain is the staged form's chain (zero, then value x coefficient fused-added over
features in ascending order, the same scale and sigmoid tail), so the bits are the staged form's; the injection role
keeps the staged form. `STRIX_HC_ROWS_TILE_CHECK=1` reruns the staged down role and compares every low value
(diagnostic). Measured (one Strix node, Qwen4 35B-A3B UD-Q4_K_XL EXACT 8K prefill, ABAB, logits and ids identical in
every arm, 81 of 81 checked HC calls with 0 differing bytes): both levers off 16216 / 16241 / 16259 ms, both on
12729 / 12743 / 12752 ms; HC trait alone 13483 ms, slab plan alone 15661 ms.

For native H32 IQ4_NL packs on HIP TURBO, FP32 activation staging (`STRIX_MOE_H32_DECODE_STAGE`, default on, `=0` off) runs
on the wave-row routed experts in both CLI and HTTP. Gate and up share one signed Hadamard image of each input
token. The slot activation applies the same transform after SiLU-times-up for down. The packed IQ4_NL scale,
codebook, leaf order and routed accumulation order are preserved. Probe: every H32 case with staging is bitwise to
the per-slot block GEMV (rows 1 and 2). Measured (one Strix node, Qwen4 35B-A3B H32, C1 TURBO 256 tokens, no MTP, same
binary, ABBA): decode 8119 / 7978 ms -> 7178 / 7168 ms (31.8 -> 35.7 tok/s), identical ids, also with the wave pair.

The native H32 pack is admitted only under `--profile turbo` (FAST refuses it until its gate v2 receipt). On that
pack, HIP TURBO selects the grouped prefill FP16 WMMA route by default at any prompt length; other tiers take it only
with `STRIX_QWEN_PROMPT_MOE_WMMA=1`, and `=0` keeps the serial rows. The loader admits the same pack for CLI and HTTP.
The WMMA route requires full MoE and respects the FP16 master off control.

Device tests: `strix-hip-lane-chain-hyper-projection-tests`, `strix-hip-moe-wave-rows-probe-tests` (differing bytes 0).
Measured: Qwen4-35B-A3B one Strix node, EXACT plain decode 59.85 -> 25.01 ms/token (16.7 -> 40.0 tok/s), AB+BA, same ids.

<a id="qwen-decode-fuse"></a>

### Qwen R1 GDN preparation fusion / Fusión de preparación GDN R1

**Control:** `STRIX_QWEN_DECODE_FUSE`. **Default:** ON (code default, same tokens; plain one-row decode 41.60 -> 41.37 ms per step, strict ABAB of 3 pairs). **OFF:** `STRIX_QWEN_DECODE_FUSE=0`.
Restart after changing the switch. `--baseline`, `STRIX_BASELINE=1`, `STRIX_QPF2K_DEFAULTS=0`
and GSQ owners disable it. `--print-effective-config` reports the resolved switch and suppression
reason in `long_context_items`; the requested environment retains its provenance.

For single-row GDN with 128-dimensional heads, one CTA owns each Q, K or V convolution head.
It uses the same device bodies as the OFF sequence: channel convolution/history update, beta/gate
transformation and the original 128-leaf Q/K normalization tree. No reduction order or BF16 rounding
boundary changes. Recurrent tiles retain their original kernel, grid and state layout. They need
complete shared Q/K heads from other CTAs; gated RMSNorm needs every output tile of its head.
These two grid barriers remain. Guarded graphs also keep normalization separate so that a failing
head cannot suppress another CTA's convolution/history update. Their convolution and beta/gate
still share a launch with their original rejection behavior. GDN islands validate the resolved
8-node ledger (10 with OFF); guarded device-position graphs retain their existing validation nodes.

Fusion is recorded only in the GDN launcher implementation identity, which is hashed into the
compiled launch plan and island organization identity. Selected GDN kernel IDs keep their existing
projection suffixes and known-window recognition in both arms. Kernel-plan, numerical execution
and saved-state/cache compatibility identities retain the same arithmetic contract; the ON/OFF
launch plan identities differ. Host identity tests cover both environments without device work.

Static counts for the 36 GDN layers: **72 launches removed per step** for unguarded R1 and GDN
islands (five core launches become three), **36** for guarded R1 (five become four). This excludes
projections, validation and QSA: `norm_rope` belongs to QSA, outside this GDN dependency chain.
The named `project_bf16_to_fp32` and `linear_to_float` kernels already compute projections and
write `round_bf16(sum)` directly into FP32 destinations; there is no separate conversion launch
to fold away. The MoE prologue additionally owns the expert workspace, quantizer and deferred-error
bindings; its tail consumes completed expert down projections. Merging those cross-operator
owners into router selection is outside this preparation change. The existing two-launch MoE
glue and all R2–R8/prefill bodies remain as before.

**Qualification:** compile-only implementation; native equality and complete-workload gates remain
pending. No measured gain is claimed. `strix-hip-gdn-decode-fuse-tests` compares device ON/OFF
workspace/core and convolution/recurrent bytes across shapes, F32/F16/BF16 small weights, carried
states, first/long position labels, graph replay and rejected nonfinite inputs. Rejected temporary
workspaces are excluded; persistent state and rejection status are compared. The post-projection
body itself has no position input. The full-model gate compares complete token IDs, consumed
frontier and all seven exported state allocations at 1K/32K, in eager and island routes.
State export excludes automatic generation organization, so the island arm pins the complete D1
and virtual/prefetch projection contract in both visits:

```sh
python3 tests/qwen_decode_fuse_gate.py --binary build/strix-hip-decode-token --model MODEL.gguf \
  --prompt-1k prompts/1k.ids --prompt-32k prompts/32k.ids --output ../private-decode-fuse-gate
```

**Español.** Activado por defecto (mismos tokens; `STRIX_QWEN_DECODE_FUSE=0` lo desactiva); sin ella se mantiene la secuencia anterior tras
reiniciar. Baseline, `STRIX_QPF2K_DEFAULTS=0` y modelos GSQ también lo desactivan. La inspección
informa del valor efectivo y del motivo de desactivación. En R1 de dimensión 128 se fusionan
convolución, transformación beta/gate y normalización Q/K con los mismos cuerpos de dispositivo,
orden de operaciones y redondeo BF16. Se conservan las barreras de rejilla antes de la recurrencia
y de RMSNorm: sus consumidores necesitan resultados de otros bloques. Los grafos con estado de
error mantienen además la normalización separada para preservar los rechazos y el historial de
convolución. Las islas verifican ocho nodos, o diez con OFF. Se eliminan estáticamente 72 lanzamientos
por paso en R1 sin guardas/islas, o 36 con guardas, para 36 capas GDN; no es una medida de velocidad.
`norm_rope` es de QSA. Las proyecciones citadas ya escriben BF16 redondeado dentro de FP32 y no
necesitan otra conversión. Router, MoE, R2–R8 y prefill conservan sus cuerpos. Solo se ha compilado;
faltan igualdad nativa y carga completa. El fixture compara bytes de salida y estado, pesos pequeños
en tres formatos, estados acumulados, grafos y guardas no finitas. El comando anterior comprueba
los tokens completos y los siete estados exportados a 1K/32K; sus ejecuciones de validación no
establecen rendimiento.

<a id="qwen-qsa-mtp-pool"></a>

### QSA MTP committed BF16 key service

The separate [MTP committed key service](engine/qsa-committed-pool.md) uses
`STRIX_QSA_MTP_POOL` and one thirteen-entry owner per session. The
[route table](engine/qsa-committed-pool.md) enables it by default on the native MTP CLI,
on HTTP serving (the single-request runner and every batch slot), and for YaRN MTP CLI factor 2 through
524288 and factor 4 through 1048576 (with rolling PLE); both `=0` off switches remain authoritative.

- **Preconditions:** HTTP serving: the single runner (`--http-batch 0` or a configuration the batch runner cannot take) and every slot of an AUTO, capped or explicit batch, one owner per slot charged per slot in the capacity fit. Includes the in-memory prefix cache. Nested scheduling, sessions, disk prefix restore, state import, serving prefixes and YaRN HTTP keep the opt-in `STRIX_QSA_MTP_POOL=1`. Product profiles do not change the decision.
- **Exactness evidence:** Bitwise per request, same binary, default vs `STRIX_QSA_MTP_POOL=0`: token IDs, prompt state digest, committed target state and the full-vocabulary logits of every committed step. `STRIX_QSA_MTP_POOL_CHECK=1` compared all 13 roles with 0 differences. Batch slots: token IDs identical per request (8.5K sequential and two concurrent cohort requests, 40K, 80K) and the built-in check 0 differences over 119.8 M scores including two-member cohort cycles. The timing-based window controller may pick a different R2/R4/R8 owner on the faster cycle, which changes speculative rows and predictor KV but not a committed token. Details in [the route document](engine/qsa-committed-pool.md#http-serving-single-runner-and-batch-slots).
- **Measured gain:** single HTTP runner, 127.6K-token prompt (131K context), dense-A8 T=8192, R2/R4/R8 prefix windows, in-memory prefix cache, one Strix Halo node, ABBA on one binary: decode 39.5 to 52.0 tok/s on the cold request (+32 %) and 41.6 to 55.8 tok/s on restored follow-up turns (+34 %); prefill unchanged (176-183 s cold, about 7 s restored); tokens identical. AUTO batch slots (98,304 context, one request at a time, one A/B pair per length, same binary): 8.5K 81.0 to 82.9 tok/s, 40K 62.4 to 80.6 tok/s, 80K 65.0 to 80.0 tok/s (+23 %, 8-row round 96.1 to 78.0 ms).
- **Off switch:** `STRIX_QSA_MTP_POOL=0`

<a id="qwen-qsa-decode-select"></a>

### QSA decode selection from 4-block maxima

**Engine:** `qwen`. **Control:** `STRIX_QSA_DECODE_SELECT`. **Default:** 1.

Select decode blocks from precomputed 4-block maxima; same selected blocks.

- **Preconditions:** Plain append-only serial decode on the CLI route (not MTP, HTTP, prompt lookup, prefix round trip, the prefix state cache, serving prefixes or graphs).
- **Automatic selection:** On when unset; explicit values win; `--baseline`, `STRIX_QPF2K_DEFAULTS=0` and the GSQ profile turn these long-context items off; `--print-effective-config` reports the requested value under `environment` and the resolved state under `long_context_items` (`enabled`, plus `suppression`: `baseline`, `gsq`, `STRIX_QPF2K_DEFAULTS=0`, `explicit-off`, or the excluded decode route such as `mtp`).
- **Fallback notice:** Below its threshold or outside the plain route, the previous exact form runs.
- **Exactness evidence:** Exact: union, score and decode fixtures byte-identical (score rows R16/R32/R64 to 262,144 blocks); at 262,143 tokens the 456-call QSA trace with these defaults is byte-identical to all levers off and the token matches; tokens identical at 32K/131K/262,080.
- **Off switch:** STRIX_QSA_DECODE_SELECT=0
- **Measured gain:** Not separately measured (no change at 131K: 50.69 vs 50.87 ms/step); an exact reorganisation for depth
- **Implementation / evidence:** [QSA launcher](../src/hip_indexed_attention_launcher.hip)

<a id="qwen-prefill-moe-merge-vec"></a>

### Vector MoE merge+commit in tiled prefill

**Engine:** `qwen`. **Control:** `STRIX_PREFILL_MOE_MERGE_VEC`. **Default:** 1.

The certified routed-MoE merge+commit handles four adjacent outputs per thread (vector raw-dot loads, packed BF16 stores); each output keeps its own guards and its slot-ordered FP32 FMA chain.

- **Preconditions:** Tiled prefill with the certified merge+commit tail (STRIX_QPF2K_MOE_MC); hidden size divisible by 4 and 16-byte raw-dot/accumulation rows, 8-byte output rows; otherwise the scalar merge runs.
- **Automatic selection:** On when unset; explicit values win; `--baseline`, `STRIX_QPF2K_DEFAULTS=0` and the GSQ profile turn it off; `--print-effective-config` reports it under `long_context_items`.
- **Fallback notice:** Unaligned views or widths run the scalar merge+commit.
- **Exactness evidence:** Exact: merge+commit fixture (synthetic, crafted, real layers; NaN/Inf/large-dot, bad-route, weight-above-one and H-1 injections) 1712 comparisons byte-identical to the scalar merge incl. the accumulation view; plain default command 4K/32K: 32 generated tokens identical on/off.
- **Off switch:** STRIX_PREFILL_MOE_MERGE_VEC=0
- **Measured gain:** -0.19 ms per T8192 admitted merge call (3.81 vs 3.99 ms, real layers); about -0.02 s at 32K
- **Implementation / evidence:** [MoE merge+commit](../src/hip_moe_prefill_commit.inc)

<a id="qwen-qsa-cache-only"></a>

### Last-layer cache-only QSA step on headless prefill blocks

**Engine:** `qwen`. **Control:** `STRIX_QSA_CACHE_ONLY`. **Default:** 1.

A headless tiled block already stops after its last state-writing step, the last layer's QSA step. That step now writes only what the session keeps: its input projections run unchanged, then only the k norm/rotation and the raw index-key / KV append (BF16 or int8, with the journal); pooled keys, block scores, selection, union, attention and the output projection are skipped because nothing reads them.

- **Preconditions:** Tiled prefill blocks without a head and without a step observer whose last state-writing step is a QSA layer (STRIX_PREFILL_PIPE bit 64 cut active); the MTP route (step observer) and blocks with a head run the full step.
- **Automatic selection:** On when unset; `=0`, `--baseline`, `STRIX_QPF2K_DEFAULTS=0` and the GSQ profile run the full step; `--print-effective-config` reports it under `long_context_items`. Persistent state is unchanged, so the value stays out of the prefix/session cache namespace (as the other exact startup settings).
- **Fallback notice:** Any other block, or a QSA step outside the full-T rows entry, runs the full step.
- **Exactness evidence:** Exact: plain default command, same binary on/off: full logits of the prefill and of 32 decode steps byte-identical with tokens at 4K (not admitted, one block with a head) and 32K (T8192, three headless blocks); 262K YaRN serial route: 32 generated tokens identical in four alternating runs (no logits/state digest on that route).
- **Off switch:** STRIX_QSA_CACHE_ONLY=0
- **Measured gain:** 262K YaRN serial prefill, 2 runs per arm alternating: 191.04 / 193.21 s on vs 194.76 / 200.17 s off (means 192.1 vs 197.5 s; adjacent pairs -1.6 to -7.0 s); 32K: neutral on the current T16384 route (one headless block; +0.04 / +0.07 s mean in two runs per order), -0.41 s on the earlier T8192 route (three headless blocks)
- **Implementation / evidence:** [QSA launcher](../src/hip_indexed_attention_launcher.hip), [prefill runtime](../src/known_prefix_prefill_runtime.cpp)

<a id="qwen-prefill-final-cone"></a>

### Final-block cone: final hyper mix on the trailing rows only

**Engine:** `qwen`. **Control:** `STRIX_PREFILL_FINAL_CONE`. **Default:** 2.

Unset (= 2) cones every trailing step that touches no session state and no step observer reads (8K: the last layer's routed MoE, shared expert and mixes, steps [357,365) instead of [364,365)); `=1` cones the final mix only, `=0` runs every row. An MTP tap or a detaching prefill step hook (`STRIX_QPF2K_SCHED` bits 1 or 64) keeps the cone to the final mix. Tail cone vs final mix only (`=1`), Qwen4 8K TURBO single node, three alternating pairs: 2,724.7 / 2,725.0 / 2,715.2 ms (`=1`) vs 2,698.8 / 2,684.2 / 2,683.2 ms (default), mean -33 ms, prefill logits byte-identical.

The final block of a prompt keeps its head, and the head runs only on the logit rows (the last row). The final hyper mix before it feeds nothing else, so it now runs on the trailing rows only, through the same full-T entry and therefore with the same per-row arithmetic. The last layer's MoE and MLP injection are not coned: the MTP predictor builds one cache row from the tap of every prompt row.

- **Preconditions:** The final tiled prefill block keeps its head, uses whole 8-row tiles and exceeds `STRIX_PREFILL_FINAL_CONE_ROWS` (128 by default). Value `2` restricts every trailing stateless, unobserved step to the needed rows. An MTP tap or a detached-step hook limits it to the final mix. Value `1` always limits it to the final mix. At 8K on gfx1151, Qwen4 TURBO saved 33 ms with identical logits.
- **Automatic selection:** On when unset; `=0`, `--baseline`, `STRIX_QPF2K_DEFAULTS=0` and the GSQ profile run every row; `--print-effective-config` reports it under `long_context_items`. Persistent state is unchanged, so the value stays out of the prefix/session cache namespace.
- **Fallback notice:** Headless blocks, blocks of at most `STRIX_PREFILL_FINAL_CONE_ROWS` rows, blocks with a row tail and telemetry runs execute every row. `STRIX_PREFILL_TIMING=1` prints the coned steps and rows.
- **Exactness evidence:** Exact: plain default command, same binary on/off: prefill logits byte-identical with the token at 8K (five arms) and, at 32K, the full logits of the prefill and of 48 MTP decode steps byte-identical with the tokens. A first form that ran the final mix through the 8-row tile entry was rejected: its prefill logits differed (up to 0.0044) because the full-T entry uses the FP16-output route.
- **Off switch:** STRIX_PREFILL_FINAL_CONE=0
- **Measured gain:** 8K single node, three alternating off/on pairs: 4,764.0 / 4,752.7 / 4,727.8 ms off vs 4,707.7 / 4,717.4 / 4,677.9 ms on (means 4,748.2 vs 4,701.0 ms, -1.0 %; adjacent pairs -56 / -35 / -50 ms); 32K with 48 decode steps, one pair: 21.11 s off vs 21.00 s on (within run noise)
- **Implementation / evidence:** [prefill runtime](../src/known_prefix_prefill_runtime.cpp)

<a id="host-wait-policy"></a>

### Blocking host wait (shared host wait policy)

**Engine:** `qwen`. **Control:** `STRIX_HOST_WAIT`. **Default:** block (Qwen decode app); other engines keep the runtime schedule unless they select one.

How a host thread waits for the device is one shared policy: `runtime` (no device flag), `spin`, `yield` or `block`. An engine names its choice once after the device bind and `STRIX_HOST_WAIT` overrides it. The Qwen decode app selects `block`; the DeepSeek expert server's `--busy-poll` selects `spin` through the same call.

- **Preconditions:** Any HIP binary that calls the shared policy after the device bind (strix::device::set_host_wait). The HIP runtime's own schedule busy-waits on device completion, which keeps one host core at 100 % for the whole prefill.
- **Automatic selection:** Each engine's choice; `STRIX_HOST_WAIT=runtime|spin|yield|block` overrides it and any other text is refused at start. The value stays out of the prefix/session cache namespace. The receipt line `host wait: <policy> (engine|STRIX_HOST_WAIT)` is printed at start.
- **Fallback notice:** Engines that do not call the policy keep the runtime schedule.
- **Exactness evidence:** Exact: the policy only changes how the host thread waits for the device. Prefill logits and tokens byte-identical between spin, block and the runtime schedule at 8K and between spin and block at 32K.
- **Off switch:** STRIX_HOST_WAIT=runtime (or spin)
- **Measured gain:** Host CPU time, not speed. 8K: host user CPU 2.3 s (block) vs 5.8-6.1 s (spin / runtime schedule), busiest thread 61-68 % vs 97-98 %; request 1,730 / 1,762 / 1,729 tok/s block vs 1,723 / 1,738 / 1,770 spin (three pairs, no ordered difference). 32K, two pairs: 18.90 / 18.84 s block vs 19.00 / 18.89 s spin, host user CPU 11.5 / 10.7 s vs 19.4 / 18.9 s. Power: the device power sensor (0.5 s samples) does not separate the arms (32K 135 / 137 W block vs 138 / 136 W spin; 8K 113-122 W both), so no watt saving is claimed.
- **Implementation / evidence:** [device gate](../include/strix/device/hip_gate.hpp), [HIP side](../src/device/hip_gate.cpp)

<a id="qwen-qsa-score-rows64"></a>

### QSA scorer R64 above 65,536 blocks

**Engine:** `qwen`. **Control:** `STRIX_QSA_SCORE_ROWS64`. **Default:** 1 (from 65,536 blocks; per-group 64-row scoring follows the policy).

Use 64-row scorer tiles at very long contexts (previously pinned to 16 rows above 262K).

- **Preconditions:** Scorer from 65,536 blocks, i.e. beyond the native 262,144-token context: no effect on native runs today.
- **Automatic selection:** On when unset; explicit values win; `--baseline`, `STRIX_QPF2K_DEFAULTS=0` and the GSQ profile turn these long-context items off; `--print-effective-config` reports the requested value under `environment` and the resolved state under `long_context_items` (`enabled`, plus `suppression`: `baseline`, `gsq`, `STRIX_QPF2K_DEFAULTS=0`, `explicit-off`, or the excluded decode route such as `mtp`).
- **Fallback notice:** Below its threshold or outside the plain route, the previous exact form runs.
- **Exactness evidence:** Exact: union, score and decode fixtures byte-identical (score rows R16/R32/R64 to 262,144 blocks); at 262,143 tokens the 456-call QSA trace with these defaults is byte-identical to all levers off and the token matches; tokens identical at 32K/131K/262,080. R64 evidence is fixture-only: no native shape reaches 65,536 blocks.
- **Off switch:** STRIX_QSA_SCORE_ROWS64=0
- **Measured gain:** scorer at 1M tokens R16 -> R64 -42 %
- **Implementation / evidence:** [QSA launcher](../src/hip_indexed_attention_launcher.hip)

`STRIX_QSA_POOL_PACKED=1` adds packed BF16 keys to the FP32 pool. Explicit value `2`
stores the BF16 image alone and uses it for the ranges and fallbacks as well.
The default `0` keeps the FP32 pool.

<a id="qwen-qsa-window-grouped-score"></a>

### QSA grouped window attention score

**Engine:** `qwen`. **Control:** `STRIX_QSA_WINDOW_ATTN_V2`. **Default:** 1.

Single-session MTP verify windows (2/4/8 rows) score QSA attention with one wave per group of 12 query heads that
share a KV head, so each key row is loaded once per group instead of once per head (8 slots per wave at 2 rows, 16
at 4-8 rows). The MTP draft step scores with four heads per wave in place of its one-block score kernel. Softmax and
value/gate keep their kernels; prefill tiles and multi-session cohort windows are untouched.

- **Preconditions:** BF16 KV cache, head_dim 256, a multiple of 12 query heads per KV head for windows (of 4 for the draft step); the draft step only where it runs the one-block score kernel (`STRIX_QPERSIST_DRAFT_SCORE` unset). Int8 KV, other shapes, prefill and cohort windows keep the previous score kernels.
- **Automatic selection:** On when unset. Off with `STRIX_QSA_WINDOW_ATTN_V2=0` (also `off` / `false`), `--baseline` / `STRIX_BASELINE=1` and `STRIX_QPF2K_DEFAULTS=0`. An explicit `STRIX_QSA_WINDOW_GROUPED=1` or `STRIX_QSA_SCORE_SLOTS` other than 4 keeps the explicitly selected window score kernel.
- **Fallback notice:** Unadmitted shapes run the previous kernels without a notice.
- **Exactness evidence:** Exact by construction: per (row, head, slot) the same products, the same pairs and the same reduction tree, and every product and addition is operand-pinned (inline `v_mul_f32` / `v_add_f32`) to the order of the kernel it replaces, so results are byte-identical including NaN payloads. `strix-hip-qsa-window-attn-v2-tests` compares raw scores, probabilities, outputs and A8 codes/deltas byte for byte against the replaced production kernels (counts 1..2051, contiguous and sparse selections, non-finite inputs including NaN keys and queries with distinct payloads) and checks the routing. MTP decode A/B, 2 rounds: complete token IDs identical, 34 exactness checks pass.
- **Off switch:** STRIX_QSA_WINDOW_ATTN_V2=0
- **Measured gain:** MTP decode with 1K-token prompts +3.0 to +5.7 % (code prompt 59.25 -> 61.98 tok/s, +4.6 %, windows of 2 rows +3.1 %, of 8 rows +4.7 %; prose prompt +4.2 %, 2 rows +3.0 %, 8 rows +5.7 %). Score kernel at 2,051 selected tokens: 170 / 327 / 640 us -> about 19 / 30 / 55 us per call at 2 / 4 / 8 rows; draft score 326 -> 17 us.
- **Implementation / evidence:** [QSA launcher](../src/hip_indexed_attention_launcher.hip), [fixture](../tests/hip_qsa_window_attn_v2_tests.hip)

### Exact options that remain opt-in

MoE PK/MERGE, QSA_OUT16, attend pairing and `STRIX_QPF2K_HC_LOWBAND` are exact experiments with neutral or unmeasured complete-workload
gains. They are not part of the default set. Do not infer an environment spelling from these experiment names;
use only controls exposed by the current source and require the corresponding device gates before promotion.

<a id="qwen-serve-api"></a>

### HTTP API surface: Responses route, capabilities, stream receipts, keepalive

**Engine:** `qwen` (also `strix-deepseek41-serve`, same shared server layer). **Control:** `--http-responses`,
`--http-capabilities`, `--http-stream-receipts`, `--http-sse-keepalive`. **Default:** on, on, on, 10 seconds.

Serving features that change no generated token: a stateless `POST /v1/responses` route translated onto the chat
prompt path, a versioned `GET /v1/capabilities` document, the applied policy (requested vs effective sampling and
output limit, each sampling filter with its source, the effective seed of a sampled request) at the start and end of
every stream, and SSE keepalive comments while a stream waits. Sampling filters resolve request -> built-in (no server-only
defaults: the `--http-default-temperature/-top-k/-top-p/-min-p` flags are retired), and an omitted temperature is
greedy whatever filters the request carries, as before. An unseeded sampled request takes the command line's seed
(0), echoed in the receipt (stream receipts on), so the same request reproduces it.

- **Preconditions:** `--http-serve` (Qwen) or the DeepSeek serve app.
- **Automatic selection:** Always on in the server; a request disables its keepalive with `"strix":{"keepalive":false}`.
- **Fallback notice:** Unsupported Responses fields are refused with a 400 naming the field; nothing is ignored silently.
- **Exactness evidence:** Responses prompt IDs equal the equivalent chat request (CPU tests); greedy token IDs equal with
  the features on and off, and the stream bytes with every switch off equal the previous build after normalizing ids
  and timings (GPU gate).
- **Off switch:** `--http-responses off`, `--http-capabilities off`, `--http-stream-receipts off`, `--http-sse-keepalive 0`

<a id="qwen-serve-constraints"></a>

### Constrained JSON output

**Engine:** `qwen`. **Control:** `--http-constraints`. **Default:** on (requests opt in with `response_format` /
`text.format`).

Token selection restricted to a declared JSON language (`json-object` or a `strix-json-schema-v1` schema), greedy, on a
resolved `mtp-host` / `serial-host` route for the constrained request only.

Host selection defaults to admitted serial-equivalent MTP windows (`mtp-host`), with
`serial-host` fallback and per-request route/reason receipts. Argmax-first selection
(`--http-selection-fast`, default on) skips the mask walk, and on `mtp-host` the logits readback, for rows whose
unmasked argmax the constraint admits (same token IDs). No speed claim;
[route admission and exactness](engine/serving/serving.md#policy-selection-routes).

- **Preconditions:** `--http-serve`; a request with `response_format` / `text.format` `json_object` or `json_schema`,
  greedy, no stop strings, no tools.
- **Automatic selection:** Only requests that ask for it; other requests and other batch slots are unchanged.
- **Fallback notice:** Unsupported schema keywords, sampling, stop strings or tools are refused with a 400; output is
  never produced unconstrained in their place.
- **Exactness evidence:** Constrained output is exact relative to its declared constrained target (masked greedy), not
  to unconstrained greedy. Unconstrained requests, alone and sharing the batch with constrained ones, keep their token
  IDs (GPU gate).
- **Off switch:** `--http-constraints off`; `--http-selection-mtp off` keeps policy selection serial; `--http-selection-fast off` walks the full mask for every row

<a id="qwen-serve-progress"></a>

### SSE prefill progress

**Engine:** `qwen` (switch also on `strix-deepseek41-serve`). **Control:** `--http-sse-progress-interval`. **Default:** 1 second.

Streamed requests receive `: progress {"phase","prefilled_tokens","cached_tokens","total_tokens"}` SSE comments while
they prefill, from a host snapshot the engine updates after each completed prefill unit (no added device synchronization).

- **Preconditions:** a streamed request on an engine that reports progress (Qwen).
- **Automatic selection:** On; a request opts out with `"strix":{"progress":false}`.
- **Fallback notice:** Engines without reports send no progress comments (keepalive comments still apply).
- **Exactness evidence:** Comments are outside the data events: full token IDs and data events are identical with
  progress on and off (GPU gate).
- **Off switch:** `--http-sse-progress-interval 0`

<a id="qwen-serve-thinking-budget"></a>

### Thinking budget policy

**Engine:** `qwen`. **Control:** `--http-thinking-budget`, `--http-anthropic-thinking-budget`. **Default:** available
(requests opt in); Messages `budget_tokens` noted, not enforced.

`thinking-budget-v1` closes reasoning no later than the request's budget by feeding the end-of-thinking token and the
template separator through target execution, then lets the answer run (greedy or JSON-constrained).

Host selection defaults to admitted serial-equivalent MTP windows (`mtp-host`), with
`serial-host` fallback and per-request route/reason receipts. No MTP speed claim;
[route admission and exactness](engine/serving/serving.md#policy-selection-routes).

- **Preconditions:** `--http-serve`; a request with `strix.thinking_policy` (or Messages `budget_tokens` with
  `--http-anthropic-thinking-budget enforce`), thinking on, greedy, no stop strings, no tools.
- **Automatic selection:** Only requests that ask for it; they use the resolved `mtp-host` / `serial-host` route, other slots unchanged.
- **Fallback notice:** Impossible budgets and unsupported combinations are refused with 400.
- **Exactness evidence:** Changes tokens by design (declared policy, reported as `closure: natural|forced`). A budget that
  is never reached yields the same token IDs as ordinary speculative greedy decoding (GPU gate).
- **Off switch:** `--http-selection-mtp off` keeps policy selection serial; `--http-thinking-budget off`; Messages budgets are enforced only with `--http-anthropic-thinking-budget enforce`

<a id="qwen-serve-logprobs"></a>

### Logprobs and logit transforms

**Engine:** `qwen`. **Control:** `--http-logprobs`, `--http-logit-transforms`. **Default:** available (requests opt in).

`logprobs` / `top_logprobs` report the log-softmax of the exact row each token was selected from. `logit-transform-v1`
applies repetition (on raw logits), presence and frequency penalties and `logit_bias` before greedy selection.

Host selection defaults to admitted serial-equivalent MTP windows (`mtp-host`), with
`serial-host` fallback and per-request route/reason receipts. No MTP speed claim;
[route admission and exactness](engine/serving/serving.md#policy-selection-routes).

- **Preconditions:** `--http-serve`; greedy requests (sampling with these is refused for now).
- **Automatic selection:** Only requests that ask for them (non-neutral values); they use the resolved `mtp-host` / `serial-host` route.
- **Fallback notice:** Neutral values (zero penalties, empty bias, `logprobs` false) keep the ordinary route.
- **Exactness evidence:** Logprobs never change the selected tokens: IDs equal ordinary speculative greedy decoding
  (GPU gate). Transforms change tokens by design and are labelled `greedy-logit-transform-v1`.
- **Off switch:** `--http-logprobs off`, `--http-logit-transforms off`; `--http-selection-mtp off` keeps policy selection serial

<a id="qwen-rtx-tail-large"></a>

### RTX prefill tail-large block schedule

**Engine:** `qwen`. **Control:** `--block-schedule default|tail-large`, `STRIX_QWEN_TAIL_LARGE=0`. **Default:** `tail-large`.

The CUDA prefill service moves a short final remainder block to the front so the last block, whose transfer
cannot overlap later compute, is a large one. Rows stay chronological; only block sizes move.

- **Preconditions:** CUDA Qwen prefill service on the RTX PRO with node import; prompts whose final block is smaller than its predecessor.
- **Exactness evidence:** Every exported state component is byte-identical between the original order and tail-large at 1100, 8191 and 32767 rows (with and without MTP, release-by-layer on and off, plus an explicit final-block reservation); greedy IDs equal node-only prefill.
- **Off switch:** `--block-schedule default` (or `"block_schedule":"default"` per request); `STRIX_QWEN_TAIL_LARGE=0` for the gate harness.
- **Measured gain:** TTFT -12.7 % at 1K, -7.9 % at 8K, -5.0 % at 32K against the original order.
- **Implementation / evidence:** [CUDA Qwen prefill scheduling](engine/serving/qwen-cuda-prefill.md)

<a id="qwen-yarn-mtp"></a>

### YaRN long-context MTP CLI

**Engine:** `qwen`. **Control:** `--rope-yarn 2|4 --context C` with a verified MTP bundle (or `--mtp`), `--mtp-bundle FILE`, `STRIX_QWEN_YARN_MTP=0`, `STRIX_QSA_MTP_POOL`, `STRIX_PLE_ROLLING`. **Default:** table-backed QSA MTP pool and rolling PLE for factor 2 through 524,288 and factor 4 through 1,048,576 positions when admitted.

Speculative MTP decode on the static YaRN CLI route, with the committed QSA MTP pool and rolling PLE reads so that a
1,048,576-position context fits one node. YaRN itself stays opt-in because it changes outputs against native rotary.

- **Preconditions:** CLI only (HTTP refuses YaRN); explicit `--context`; pinned sidecar and version-3 golden; memory admission with a 4 GiB physical margin. The [storage admission ladder](engine/speculative/mtp-native-cli.md#explicit-yarn-mtp-cli) tries defaults, H1024/cap268435456/ring256/PIPE-default, then H256/cap33554432/ring64/PIPE0. Only memory refusal advances it; explicit environment values pin each knob. `storage_ladder_step` and chosen sizes appear in inspection and run receipts.
- **Exactness evidence:** Against serial YaRN at 1,048,576 positions (factor 4, real prose prompt): all 256 generated tokens, every committed step's full-vocabulary logits, prompt and final target state and predictor state are identical between MTP with the pool, plain serial YaRN and MTP with the pool off. 262K (full scope) and 524K (target scope) are identical as well.
- **Automatic selection:** a bare `--rope-yarn` command selects MTP when `<model>.mtp-bundle.json` (or `--mtp-bundle FILE`) verifies against its pins; the calibration golden is read from the bundle directory or generated once into the user cache (`$XDG_CACHE_HOME/strix-engine/goldens`); any bundle failure before mutation falls back to serial YaRN with one notice. At 131,072 positions the bare command with an empty golden cache matched serial YaRN on all 256 tokens, the full logit ledger and target state.
- **Off switch:** `STRIX_QWEN_YARN_MTP=0` (or no bundle and no `--mtp`) keeps serial YaRN; `STRIX_QSA_MTP_POOL=0` and `STRIX_PLE_ROLLING=0` restore the previous pool and PLE paths.
- **Measured gain:** MTP speculative decode on YaRN contexts through 1,048,576 positions on one node; serial YaRN is the comparator.
- **Implementation / evidence:** [YaRN MTP CLI](engine/speculative/mtp-native-cli.md#explicit-yarn-mtp-cli)

<a id="qwen-tool-draft"></a>

### Tool-call frame drafts

**Engine:** `qwen`. **Control:** `STRIX_BATCH_TOOL_DRAFT`, request field `tool_draft`, `STRIX_TOOL_DRAFT_PREFIX_GATE`. **Default:** ON (batched decoding).

Inside a tool-call frame, the MTP draft chain proposes the continuation of an earlier closed frame once the open frame's first 16 committed tokens match that frame. The target verifies every proposed row.

- **Preconditions:** Batched MTP decoding with a chat template that defines tool-call frame tokens.
- **Exactness evidence:** Drafts only: the target verifies every row, so committed tokens are unchanged; 9 tool-call cases 54/54 exact, 24/24 on repeated waves, and 18/18 default against off in one process.
- **Off switch:** `STRIX_BATCH_TOOL_DRAFT=0` (or `"tool_draft":false` per request); `STRIX_TOOL_DRAFT_PREFIX_GATE=0` restores the ungated drafter
- **Measured gain:** Tool-call traces: one case +3.3 to +3.5 %, all others within -0.08 to +0.9 %.
- **Implementation / evidence:** [frame drafts](../include/strix/spec/lookup/mtp_frame_draft.hpp)

<a id="qwen-ple-warm-parallel"></a>

### Parallel cold PLE table populate

**Engine:** `qwen`. **Control:** `STRIX_PLE_WARM_PARALLEL=0`. **Default:** ON.

When the file-backed PLE table is not in the page cache (another model evicted it), its non-resident 64 MiB chunks are first read from up to 16 threads; the existing random-access warm then only maps resident pages.

- **Preconditions:** Linux; file-backed PLE table; `STRIX_PLE_WARM` enabled; not with `STRIX_MODEL_COPY_ALL` or an admitted PLE reclaim. Best effort (prefault only).
- **Exactness evidence:** Load path only: advisory reads of the same file bytes; generated text, tokens and finish reasons identical with and without it (5 requests).
- **Off switch:** `STRIX_PLE_WARM_PARALLEL=0` keeps the single random-access pass
- **Measured gain:** Cold start: listening 137.8 to 83.8 s, first response 139.3 to 91.9 s, PLE warm 94.1 to 6.4 s; restart with a partly cached table: listening 23.3 to 7.9 s. Decode unchanged.
- **Implementation / evidence:** [implementation status](reference/implementation-status.md)

## DeepSeek two-node

```sh
strix-deepseek41-serve MODEL.gguf --rank R --transport usb4auto
```

Launch one rank on each node using the same assets and compatible transport configuration. Plain rank,
batch, prefill and serve invocations resolve the production configuration. The EP prefill transport spelling
is `usb4-auto`. Inspect with `--print-effective-config`. The resolver discovers packs under `STRIX_DS41_PACKS`,
then the model's `packs` directory, then the model directory. Missing prerequisites print one
`deepseek41 defaults:` notice per dropped item; explicit arguments/environment win. See
[production defaults](models/deepseek-v4.1/production-defaults.md).

`STRIX_DS41_BASELINE=1` stops pack/draft/argv injection and sets the nine recent defaults off unless explicitly
overridden: grouped shared work, shared down, MoE prefill, dense selector, three attention settings, serving
warm-up and calibration. Older kernel/transport defaults remain; disable them individually for an older reference.
The combined qualified build measured 1K/8K TTFT 2.098 -> 1.954 s / 11.090 -> 9.757 s, R1 -1.9%,
R6 -2.4%, N8 -2.2%, and warmed C1 43.58 -> 48.00 tok/s. These are build gains, not item attribution.

<a id="ds-prepared-load"></a>

### Prepared rank-local expert loading

**Engine:** `deepseek`. **Control:** `STRIX_DS41_PREPARED_LOAD; STRIX_DS41_PREPARED_ROOT`. **Default:** auto discovery.

- **Preconditions:** An offline-prepared local EP/TP pack whose manifest exactly matches the model, overlay, trellis/environment, rank/world, EP/TP and down layout. Serve with expert TP and device prefill uses TP dup; the measured packs were TP packed.
- **Automatic selection:** Immediate children of STRIX_DS41_PREPARED_ROOT, else XDG_CACHE_HOME/strix/ds41-prepared, else HOME/.cache/strix/ds41-prepared; lexical first valid match. Manifest validation and payload size checks only at discovery; chunks verified before upload. Runtime never writes packs.
- **Fallback notice:** One concise no-match line and original loader for automatic misses; explicit directory rejections retain their reason and original loader fallback.
- **Exactness evidence:** R1 tokens (63 position records) identical in every arm on two Strix Halo nodes, production identity, fresh process per arm, ABBA x2, for both the explicit-directory and the default-discovery A/B; TP packed packs accepted on both ranks (72 GiB/node).
- **Off switch:** STRIX_DS41_PREPARED_LOAD=0. An explicit directory bypasses discovery.
- **Measured gain:** Default discovery vs STRIX_DS41_PREPARED_LOAD=0, fresh process per arm, ABBA x2: whole-run wall -22.1 s mean (66.0 -> 43.8 s; discovery 43.78-43.86 s, original loader 59.6-81.8 s, its first visit with a cold page cache). Explicit-directory A/B: -20.6 s (63.7 -> 43.0 s).
- **Implementation / evidence:** [Prepared-load contract and one-time preparation](models/deepseek-v4.1/prepared-load.md), [loader](../src/hip_ds41_prepared_load.hpp).

<a id="ds-packs"></a>

### Production dense overlay

**Engine:** `deepseek`. **Control:** `STRIX_DS41_OVERLAY; STRIX_DS41_CB4`. **Default:** auto.

Discover c-u6.gguf and enable CB4.

- **Preconditions:** Complete production packs with valid model content.
- **Automatic selection:** Set overlay and CB4=1 only when packs are found; existing environment wins.
- **Fallback notice:** Missing resolver prerequisites print a `deepseek41 defaults:` notice; ordinary operator shape dispatch has no universal decline notice. Explicit incompatible configurations retain errors.
- **Exactness evidence:** Both-rank reference gates compare prefill logits/state digests, greedy token IDs, verify rows and batch rows with fixed Q2 experts, dense overlay and trellis packs; pack identity changes require their separate quality reference.
- **Off switch:** STRIX_DS41_OVERLAY=0
- **Measured gain:** No isolated measurement
- **Implementation / evidence:** [Resolver](../src/deepseek41_pair_defaults.cpp), [contract](models/deepseek-v4.1/production-defaults.md)

<a id="ds-packs-trellis"></a>

### Production trellis dense identity

**Engine:** `deepseek`. **Control:** `STRIX_DS41_TRELLIS; STRIX_DS41_TRELLIS_MIX; STRIX_DS41_TRELLIS_SITES; STRIX_DS41_TRELLIS_DENSE_FULL; STRIX_DS41_TRELLIS_HEADOUT`. **Default:** auto.

Select ours-K4 dense, ours-K5 head, all sites, full dense and head output.

- **Preconditions:** Both packs, dense_r1 trellis library and API; excluded from the EP prefill app.
- **Automatic selection:** All-or-nothing discovered identity; no partial automatic pack set.
- **Fallback notice:** Missing resolver prerequisites print a `deepseek41 defaults:` notice; ordinary operator shape dispatch has no universal decline notice. Explicit incompatible configurations retain errors.
- **Exactness evidence:** Both-rank reference gates compare prefill logits/state digests, greedy token IDs, verify rows and batch rows with fixed Q2 experts, dense overlay and trellis packs; pack identity changes require their separate quality reference.
- **Off switch:** STRIX_DS41_TRELLIS=0; STRIX_DS41_PACKS=0 disables discovery
- **Measured gain:** No isolated measurement
- **Implementation / evidence:** [Resolver](../src/deepseek41_pair_defaults.cpp), [contract](models/deepseek-v4.1/production-defaults.md)

<a id="ds-topology"></a>

### TP attention and direct Engram

**Engine:** `deepseek`. **Control:** `--tp-attention; --engram-direct`. **Default:** auto.

Use two-rank TP attention and direct Engram reads in rank/batch apps.

- **Preconditions:** Rank/batch invocation; two-rank transport for TP attention.
- **Automatic selection:** Enable unless the corresponding explicit opt-out is present.
- **Fallback notice:** Missing resolver prerequisites print a `deepseek41 defaults:` notice; ordinary operator shape dispatch has no universal decline notice. Explicit incompatible configurations retain errors.
- **Exactness evidence:** Both-rank reference gates compare prefill logits/state digests, greedy token IDs, verify rows and batch rows with fixed Q2 experts, dense overlay and trellis packs; pack identity changes require their separate quality reference.
- **Off switch:** --no-tp-attention; --engram-mapped
- **Measured gain:** No isolated measurement
- **Implementation / evidence:** [Resolver](../src/deepseek41_pair_defaults.cpp), [contract](models/deepseek-v4.1/production-defaults.md)

<a id="ds-serve-shape"></a>

### Serving production shape

**Engine:** `deepseek`. **Control:** `--peer-timeout; --prefill-path; --slots; --prefill-rows`. **Default:** auto.

Resolve timeout 120, device prefill, 8 slots and `--prefill-rows auto`: the largest prefill piece (16384, 8192 or 4096 rows, at most the context) whose scratch and the prefill's own weights both ranks admit after the weights load (else 2048). Each piece re-reads every routed expert and replays the decoder cone, so fewer, larger pieces are faster; pieces are bitwise-exact for any size.

- **Preconditions:** Serve app and capacity for the requested slots/rows.
- **Automatic selection:** Prepend defaults before caller arguments so explicit flags win.
- **Fallback notice:** Missing resolver prerequisites print a `deepseek41 defaults:` notice; ordinary operator shape dispatch has no universal decline notice. Explicit incompatible configurations retain errors.
- **Exactness evidence:** Both-rank reference gates compare prefill logits/state digests, greedy token IDs, verify rows and batch rows with fixed Q2 experts, dense overlay and trellis packs; pack identity changes require their separate quality reference.
- **Off switch:** Explicit values override each flag (`--prefill-rows N`); STRIX_DS41_BASELINE=1 suppresses injection
- **Measured gain:** Pair, context 49152, fresh prompts: 8,399 tokens 14.57 -> 10.34 s, 32,499 tokens 60.8 -> 39.1 s (16384 vs 2048 rows), same logits and tokens.
- **Implementation / evidence:** [Resolver](../src/deepseek41_pair_defaults.cpp), [contract](models/deepseek-v4.1/production-defaults.md)

<a id="ds-pf-pieces"></a>

### 16384-row prefill pieces and local-row residual streams

**Engine:** `deepseek`. **Control:** `--prefill-rows`. **Default:** auto.

`--prefill-rows auto` stops at 16384-row pieces (candidates 16384 / 8192 / 4096): since the deferred decoder cone of non-final pieces, 32768-row pieces are slower on the pair. The two residual streams hold only this rank's rows of a row-split run (or a whole run below the split threshold), 80 KiB per row less (1.25 GiB at 16384-row pieces), so the auto estimate drops from 352 to 272 KiB per row. Same kernels, same bits.

- **Preconditions:** Two-node pair prefill with `--prefill-rows auto` (the serving default); an explicit `--prefill-rows N` is used as given.
- **Automatic selection:** The largest of 16384 / 8192 / 4096 rows that both ranks admit after the weights load; the residual sizing always applies.
- **Fallback notice:** None; explicit sizes keep their own errors.
- **Exactness evidence:** Pair logits digests and generated ids unchanged at 8,399 / 32,499 / 44,699 tokens.
- **Off switch:** --prefill-rows 32768 restores 32768-row pieces; the residual sizing has no switch (allocation only)
- **Measured gain:** Pair server TTFT, 16384 vs 32768-row pieces: 8,399 tokens 8.01 -> 7.94 s, 32,499 tokens 28.30 -> 27.44 s, 44,699 tokens 39.94 -> 38.98 s (1,049 -> 1,058, 1,148 -> 1,184, 1,119 -> 1,147 tok/s); --profile fast at 32,499 tokens 25.03 -> 24.44 s
- **Implementation / evidence:** [Resolver](../src/deepseek41_pair_defaults.cpp), [prefill](../src/hip_deepseek41_prefill.hip), [contract](models/deepseek-v4.1/production-defaults.md)

<a id="ds-draft"></a>

### Automatic DSpark and vocabulary

**Engine:** `deepseek`. **Control:** `--dspark; --dspark-vocab`. **Default:** auto.

Discover a DSpark-MXFP4 GGUF and auto vocabulary beside the model/packs.

- **Preconditions:** Draft asset; core48k.bin and core32k.bin for vocabulary; not prefix-session snapshots.
- **Automatic selection:** Missing draft disables drafting; missing vocabulary keeps full vocabulary.
- **Fallback notice:** Missing resolver prerequisites print a `deepseek41 defaults:` notice; ordinary operator shape dispatch has no universal decline notice. Explicit incompatible configurations retain errors.
- **Exactness evidence:** Both-rank reference gates compare prefill logits/state digests, greedy token IDs, verify rows and batch rows with fixed Q2 experts, dense overlay and trellis packs; pack identity changes require their separate quality reference.
- **Off switch:** --no-dspark; --dspark-vocab full
- **Measured gain:** No isolated measurement
- **Implementation / evidence:** [Resolver](../src/deepseek41_pair_defaults.cpp), [contract](models/deepseek-v4.1/production-defaults.md)

<a id="ds-engram-tp"></a>

### Engram projection split across ranks

**Engine:** `deepseek`. **Control:** `STRIX_DS41_ENGRAM_TP; STRIX_DS41_ENGRAM_READY; STRIX_DS41_ENGRAM_FROM_LEAD`. **Default:** on for steps of up to 8 rows.

The two ranks each compute half of the Engram projection's output rows (same per-row arithmetic) and exchange the
halves, instead of both reading the whole ~160 MB weight.

- **Preconditions:** Two ranks with the F8 Engram KV (STRIX_DS41_F16_AS_F8); otherwise each rank runs the full projection.
- **Automatic selection:** On for every DeviceForward / BatchForward step of up to 8 rows (decode or prompt); `=r1` restores the previous single-row-only default.
- **Fallback notice:** Without two ranks or the F8 Engram KV, the full projection runs on each rank.
- **Exactness evidence:** Bitwise: R1-R8 verify windows with rejects equal the archived full-projection digests on both ranks; batch N1/N2/N4/N8 in-process A/B (fed, argmax, gathered logits per row and final attention states) identical, also on the communicator fallbacks.
- **Off switch:** STRIX_DS41_ENGRAM_TP=0 (off), =r1 (single-row steps only); STRIX_DS41_ENGRAM_READY=0 (batch steps: halves by device copies instead of the ready views); STRIX_DS41_ENGRAM_FROM_LEAD=0 (pair batch steps: each rank reads its own Engram rows from storage)
- **Batch admission:** Startup agrees lead-row delivery on both ranks: both must enable it, have asynchronous direct readers, and fit the maximum step's row payload in scratch and communicator capacity. Either refusal restores independent reads on both ranks. Ready-view chunking checks the routes of both the full chunk and its tail before starting; any refusal uses the full-payload exchange.
- **Batch steps:** the halves go through the ready views in chunks of token rows that fit one view, each chunk's product running while the chunk before it is exchanged (same products, plain copies). On the pair only the first rank reads the Engram rows from storage and sends each layer's rows to the second in an exchange (one read of the same file instead of two; same bytes): the second rank's wait for its rows per step of eight requests goes from 1.15 to 0.37 ms. Eight requests at once: same token ids on both ranks, tok/s equal to before within run-to-run spread.
- **Measured gain:** R1 decode -0.61 ms/step (-2.1 %); verify windows (rank app, in-process ABA x4, every arm bitwise on both ranks, steps of up to 8 rows vs off): R1 -2.1 %, R2 -1.5 %, R4 -1.0 %, R6 -1.0 % (95 % intervals below zero), R8 -0.6 % (3/3 pairs faster)
- **Implementation / evidence:** [production defaults](models/deepseek-v4.1/production-defaults.md)

<a id="ds-engram-f16-pf"></a>

### Engram prefill projection tile with prefetch

**Engine:** `deepseek`. **Control:** `STRIX_DS41_ENGRAM_F16_PF`. **Default:** on.

The prefill Engram projection runs a 48 x 64 LDS tile (6 x 16 accumulators per lane, 1024 threads) that loads the next
128-element slab into registers while the current slab is computed, instead of the 64 x 64 tile that stages after a barrier.

- **Preconditions:** F16 Engram KV, the full aligned view (width 6144, 25600 outputs, first 0, 16-byte aligned x and weights, valid strides), 32..8192 rows, row padding at most 9/8 of the 64-row tile (49..64 rows excluded). F8 / TP-split views and other F16 projections keep enqueue_f16_rows.
- **Automatic selection:** Every prefill Engram piece (hip_deepseek41_prefill.hip) that meets the preconditions.
- **Fallback notice:** Other views and row counts take enqueue_f16_rows silently (same bits).
- **Exactness evidence:** Bitwise: every output byte equals enqueue_f16_rows (rows 1..8192 incl. tile edges 47/48/49/63/64/65/95/96/97, padded strides with guard values, 3 independent F16 weight matrices, BF16-rounded inputs with signed zeros); same per-lane chains (k = lane, lane + 32, ... ascending, separate multiply and add rounding, no contraction), same butterfly and storing lane. Compiler resources: 164 VGPR, no spill or scratch.
- **Off switch:** STRIX_DS41_ENGRAM_F16_PF=0 (read on every call); STRIX_DS41_ENGRAM_PF_TILE=48 keeps the 48 x 64 tile at every row count
- **Measured gain:** Isolated Engram projection (6144 -> 25600, event medians, interleaved arms, 3 weight copies) vs enqueue_f16_rows: rows 32 0.54x, 128 0.87x, 256 0.94x, 512 0.86x, 1024 0.86x (88.1 -> 75.8 ms), 2048 0.86x, 4096 0.86x, 8192 0.87x; 49..64 rows keep enqueue_f16_rows (64 rows: 1.16x). End-to-end TTFT not separately measured. With the separate form only (fused multiply-add off, graph capture, per-thread default stream), pieces of up to 2048 rows take a 48 x 32 tile of 512 threads (two workgroups resident per CU, 180 VGPR, no spill), same bits; separate-form timings: 1056 rows 0.998x, 2048 rows 0.992x of the 48 x 64 tile (3 rounds, 5-run medians); 8192 rows keep 48 x 64 (48 x 32 there 1.004x). STRIX_DS41_ENGRAM_PF_TILE=48 forces 48 x 64, =48x32 or =24 force those tiles (read per call).
- **Exact fused multiply-add (48 x 64 tile):** Bitwise: fmaf(w, x, acc) equals acc + w * x when w is a finite F16 value and x is zero or a BF16 value with 2^-100 <= |x| < 2^101: the product is zero or has at most 19 significant bits and lies in 2^-124 .. 2^117, so it is exact and normal under any denormal mode (kernel built with IEEE denormals, float_denorm_mode_32 = float_denorm_mode_16_64 = 3). An infinite w gives the same infinity (or NaN against a zero x) in both forms; a NaN w gives NaN in both, payload bits may differ. A per-call scan flags any other x (Inf and NaN included) and the separate form runs instead; a stream under graph capture always takes the separate form. Gate: every output byte equal to enqueue_f16_rows and to STRIX_DS41_ENGRAM_PF_FMA=0 at rows 1..8192, forced tiles, and planted wide-x rows (2^-110, 2^110, subnormal products, non-BF16 values); scan classification asserted per category (signed zeros, 2^-100 and its BF16 neighbour, 2^101 and its BF16 neighbour, Inf, NaN, non-BF16 bits) at the first, middle and last element and with padded strides; full-mantissa x on which the unchecked fused form differs while every gated arm stays equal. Fused 48 x 64 kernel: 191 VGPR, no spill; 349 v_fmac / v_dual_fmac replace 304 multiplies and 281 adds. Off: STRIX_DS41_ENGRAM_PF_FMA=0 (read per call).
- **Fused multiply-add gain:** Isolated Engram projection, 4 weight copies, interleaved arms reversed every round, 5-run medians, two runs: 8192 rows 642.9 -> 613.6 ms and 648.6 -> 620.3 ms (-4.5 / -4.4 %) vs STRIX_DS41_ENGRAM_PF_FMA=0; forced 48 x 64 tile at 2048 rows -3.5 / -1.5 %. Pieces up to 2048 rows take the fused 48 x 64 tile as well: vs the separate 48 x 32 tile, 1056 rows 0.0 / -3.8 / -3.7 %, 2048 rows -2.4 / -3.6 / -3.3 % (three rounds); the separate-only route (FMA=0, graph capture, per-thread default stream) keeps 48 x 32 there. The 48 x 32 tile keeps the separate form (its fused body reaches 192 VGPR and spills: +10..12 %). About -0.11 s per rank at 32K, extrapolated from the isolated timing (8192-row pieces per rank derived from the prefill dispatch code, ~2.44 s of Engram projection per rank). End-to-end TTFT not separately measured.
- **Implementation / evidence:** [kernel](../src/hip_ds41_layer.hip), [gate and bench](../tests/hip_ds41_engram_f16_pf_tests.hip)

<a id="ds-shared-grouped"></a>

### Grouped shared expert

**Engine:** `deepseek`. **Control:** `STRIX_DS41_SHARED_GROUPED`. **Default:** ON.

Group shared-expert SwiGLU pairs.

- **Preconditions:** Supported shared-expert shapes and production dense identity.
- **Automatic selection:** Default on; shape dispatch keeps compatible kernels.
- **Fallback notice:** Missing resolver prerequisites print a `deepseek41 defaults:` notice; ordinary operator shape dispatch has no universal decline notice. Explicit incompatible configurations retain errors.
- **Exactness evidence:** Both-rank reference gates compare prefill logits/state digests, greedy token IDs, verify rows and batch rows with fixed Q2 experts, dense overlay and trellis packs; pack identity changes require their separate quality reference.
- **Off switch:** STRIX_DS41_SHARED_GROUPED=0
- **Measured gain:** No isolated measurement
- **Implementation / evidence:** [Resolver](../src/deepseek41_pair_defaults.cpp), [contract](models/deepseek-v4.1/production-defaults.md)

<a id="ds-core"></a>

### Expert TP and batched operators

**Engine:** `deepseek`. **Control:** `STRIX_DS41_EXPERT_TP; STRIX_DS41_EXPERT_SLOTS; STRIX_DS41_ROUTES_FAST; STRIX_DS41_F16_PAIR; STRIX_DS41_TP_DOWN; STRIX_DS41_BATCH_SEGMENTS`. **Default:** ON.

Splits expert work across the pair, retains expert slots, builds integer routes faster, pairs eligible F16 projections and batches attention segments.

- **Preconditions:** Two ranks and supported expert geometry; TP down width 1152.
- **Automatic selection:** Each is on unless disabled; BATCH_SEGMENTS also covers STRIX_DS41_BATCH_ROWS16=1 (two launches per kernel for 9 to 16 request segments). Shape guards keep supported older paths.
- **Fallback notice:** Routine operator eligibility has no general decline log. Invalid expert-TP geometry fails validation; do not treat a transport change as the same numerical identity.
- **Exactness evidence:** The published two-node gates compare both ranks with the reference: prefill logits, decode token IDs, verify rows and batch rows. Keep the same Q2 experts, dense overlay and trellis packs in both arms. The newly enabled BATCH_ROWS16 segment path still needs server-level qualification of actual 9–16-row steps with mixed segment lengths and complete token/logit/state comparisons against BATCH_SEGMENTS=0; launch-splitting kernel coverage does not establish this gate. Per-rank token-stream checksums are diagnostic only and omit row/slot identity and step boundaries; equality is not proof of identical outputs.
- **Off switch:** Set one of STRIX_DS41_EXPERT_TP, STRIX_DS41_EXPERT_SLOTS, STRIX_DS41_ROUTES_FAST, STRIX_DS41_F16_PAIR, STRIX_DS41_TP_DOWN or STRIX_DS41_BATCH_SEGMENTS to 0 per comparison.
- **Measured gain:** Batch segments N8 +9%; TP down R6 -3%, N8 +1.6%
- **Public evidence:** [Two-node defaults](models/deepseek-v4.1/production-defaults.md)

<a id="ds-scheduling"></a>

### Serving interleave and draft admission

**Engine:** `deepseek`. **Control:** `STRIX_DS41_SERVE_SCHED; --dspark-ranks; --dspark-max-inflight; --draft-ranks`. **Default:** auto.

Interleaves prompt work with decode; uses both drafters and switches to plain target steps above the in-flight threshold.

- **Preconditions:** Device prefill serving; two draft ranks require the drafter assets on both ranks.
- **Automatic selection:** Device serving defaults to interleave, --dspark-ranks 2 and --dspark-max-inflight 4; batch defaults --draft-ranks 2. Row prefill keeps the compatible scheduler.
- **Fallback notice:** Scheduler selection follows the prefill path; no universal decline line. Draft proposal changes are visible in acceptance/timing, while committed tokens remain target verified.
- **Exactness evidence:** The published two-node gates compare both ranks with the reference: prefill logits, decode token IDs, verify rows and batch rows. Keep the same Q2 experts, dense overlay and trellis packs in both arms.
- **Off switch:** STRIX_DS41_SERVE_SCHED=off; independently --dspark-ranks 1, --dspark-max-inflight 0 (always draft), or batch --draft-ranks 1
- **Measured gain:** 8K under load: decode stall <=1 s instead of ~13 s; prompt TTFT about doubles
- **Public evidence:** [Two-node defaults](models/deepseek-v4.1/production-defaults.md)

<a id="ds-transport"></a>

### USB4 eager sends and fused staging

**Engine:** `deepseek`. **Control:** `STRIX_DIST_USB4_EAGER=65536; STRIX_DIST_STAGING=fused; --transport usb4gpu`. **Default:** auto.

Sends small payloads eagerly and lets TP products write/read pinned transport buffers directly.

- **Preconditions:** Two-node USB4 routes; fused staging applies to host-path routes. GPU-direct requires streams exposing that capability.
- **Automatic selection:** Eager threshold is 65536 bytes; fused staging is the default. usb4gpu chooses the device exchange only with GPU-direct streams.
- **Fallback notice:** Without GPU-direct streams the apps print gpu-direct unavailable ... host path only and use the host path with the same bits.
- **Exactness evidence:** The published two-node gates compare both ranks with the reference: prefill logits, decode token IDs, verify rows and batch rows. Keep the same Q2 experts, dense overlay and trellis packs in both arms.
- **Off switch:** STRIX_DIST_USB4_EAGER=0 or STRIX_DIST_STAGING=copy, separately; transport CLI spelling for the prefill app is usb4-gpu
- **Measured gain:** Eager R1 +2.8%; fused staging R1 -0.2..-0.4 ms/token
- **Public evidence:** [Two-node defaults](models/deepseek-v4.1/production-defaults.md)

<a id="ds-ready"></a>

### Ready views, CRC overlap and deferred checks

**Engine:** `deepseek`. **Control:** `STRIX_DIST_CRC_PARALLEL; STRIX_DIST_HOST_CRC_OVERLAP; STRIX_DIST_HOST_CHUNK_BYTES=1048576; STRIX_DIST_STAGED_READY_BYTES=262144; STRIX_DS41_READY_LEAN; STRIX_DS41_MOE_READY; STRIX_DS41_OB_READY_EPILOGUE; STRIX_DS41_READY_READS_ONLY; STRIX_DS41_TRELLIS_OB_READY; STRIX_DIST_CRC_DEFER`. **Default:** auto.

Publishes readiness from producers, reduces staging copies and overlaps CRC work with transfer without removing corruption checks.

- **Preconditions:** Compatible ready-view routes and identical transport modes on both ranks; trellis ready applies at trellis o_b sites.
- **Automatic selection:** Ready lean/MoE and trellis ready are on; epilogue/reads-only follow READY_LEAN. Chunks default to 1 MiB, readiness views to 256 KiB; CRC defer checks TX/RX via the next trailer.
- **Fallback notice:** Routes without ready views retain the previous staging/checks; Q8 o_b epilogues do not run at trellis o_b sites. There is no universal decline notice. Corruption fails the step and mixed deferred modes fail immediately.
- **Exactness evidence:** The published two-node gates compare both ranks with the reference: prefill logits, decode token IDs, verify rows and batch rows. Keep the same Q2 experts, dense overlay and trellis packs in both arms. Transport integrity gates remain required; token equality alone does not exercise corruption handling.
- **Off switch:** Set one boolean above to 0 per comparison; STRIX_DIST_HOST_CHUNK_BYTES=0 selects one piece, STRIX_DIST_STAGED_READY_BYTES=0 removes readiness views.
- **Measured gain:** CRC overlap bundle R6 -1.37%, N8 -1.77%; trellis ready + deferred CRC R1/R6/N8 -1.6/-1.9/-0.7%
- **Public evidence:** [Two-node defaults](models/deepseek-v4.1/production-defaults.md)

<a id="ds-overlap"></a>

### Shared expert overlap and late HC

**Engine:** `deepseek`. **Control:** `STRIX_DS41_BATCH_SHARED=overlap; STRIX_DS41_LATE_HC_LAYERS=all`. **Default:** auto.

Hides shared-expert work and attention-site HC mixes inside exchange waits.

- **Preconditions:** Eligible batch half-sum / attention o_b exchanges; late HC does not combine with BATCH_PREFETCH.
- **Automatic selection:** Batch shared defaults to overlap; late HC defaults to all eligible layers. With batch prefetch the late-HC path stays out.
- **Fallback notice:** Ineligible overlap retains the preceding ordering without a general decline line; explicit split shared mode remains a separate choice.
- **Exactness evidence:** The published two-node gates compare both ranks with the reference: prefill logits, decode token IDs, verify rows and batch rows. Keep the same Q2 experts, dense overlay and trellis packs in both arms.
- **Off switch:** STRIX_DS41_BATCH_SHARED=off or STRIX_DS41_LATE_HC_LAYERS=none, separately
- **Measured gain:** Shared overlap N1/N2/N4/N8 -2.8/-3.2/-5.1/-5.2%; late HC R1 -0.2 ms, R6 -0.35 ms
- **Public evidence:** [Two-node defaults](models/deepseek-v4.1/production-defaults.md)

<a id="ds-prefill"></a>

### Final KV ownership and Engram cache

**Engine:** `deepseek`. **Control:** `STRIX_DS41_PREFILL_FINAL_KV=all; STRIX_DS41_ENGRAM_PAYLOAD_CACHE`. **Default:** auto.

Transfers final state instead of intermediate FP32 K/V and caches repeated Engram payloads.

- **Preconditions:** Row-split prefill with final ring/compressed-state owners; a cache budget that fits memory.
- **Automatic selection:** Final KV defaults to all; payload caching is on with STRIX_DS41_ENGRAM_PAYLOAD_CACHE_MIB controlling its cap.
- **Fallback notice:** Cache misses use normal reads. No general decline line is printed for these ordinary selections.
- **Exactness evidence:** The published two-node gates compare both ranks with the reference: prefill logits, decode token IDs, verify rows and batch rows. Keep the same Q2 experts, dense overlay and trellis packs in both arms. Final KV qualification used prefill --reference and identical decode continuation.
- **Off switch:** STRIX_DS41_PREFILL_FINAL_KV=none or STRIX_DS41_ENGRAM_PAYLOAD_CACHE=0, separately
- **Measured gain:** Final KV 8K 714.9 -> 729.4 tok/s; cache 32K TTFT -1.63%
- **Public evidence:** [Two-node defaults](models/deepseek-v4.1/production-defaults.md)

<a id="ds-prefetch"></a>

### Q8 exchange read-ahead

**Engine:** `deepseek`. **Control:** `STRIX_DS41_BATCH_PREFETCH; STRIX_DS41_PREFETCH_SIDE; STRIX_DS41_PREFETCH_ROW_MB; STRIX_DS41_DECODE_PREFETCH`. **Default:** auto.

Reads future dense weights into MALL while the ranks wait for exchange.

- **Preconditions:** Q8 o_b exchange waits; trellis sites use their own packs and are skipped.
- **Automatic selection:** Batch defaults to 24 MB with side stream on and 3 MB per row; decode defaults to 2 MB per row in the o_b window. Only Q8 sites read ahead.
- **Fallback notice:** Trellis sites skip read-ahead silently. PREFETCH_SIDE=0 chooses the main-stream form rather than disabling all prefetch.
- **Exactness evidence:** The published two-node gates compare both ranks with the reference: prefill logits, decode token IDs, verify rows and batch rows. Keep the same Q2 experts, dense overlay and trellis packs in both arms.
- **Off switch:** STRIX_DS41_BATCH_PREFETCH=0 or STRIX_DS41_DECODE_PREFETCH=0, separately
- **Measured gain:** Batch N2/N4/N8 -2.1/-4.9/-3.3%; decode R6 -1.8% on Q8 sites
- **Public evidence:** [Two-node defaults](models/deepseek-v4.1/production-defaults.md)

<a id="ds-index"></a>

### Indexer pruning and shared segment geometry

**Engine:** `deepseek`. **Control:** `STRIX_DS41_IDX_DIRECT; STRIX_DS41_IDX_CAND_FILTER; STRIX_DS41_ATTN_SEG_HPW`. **Default:** auto.

Skips redundant indexing, scores only candidates and shares eligible segment launch geometry.

- **Preconditions:** Direct indexing count <=512; candidate filtering at pool layers above 16K entries; shared heads-per-wave for N8 segments.
- **Automatic selection:** Each switch is on; its count/context/segment predicate decides whether the optimized form applies.
- **Fallback notice:** Outside the predicate the previous indexer/segment form runs without a general decline line.
- **Exactness evidence:** In-process ABA x3 per cell compared tokens, logits slices and attention states on both ranks; prefill 32K/400 rows compared logits and state digest.
- **Off switch:** STRIX_DS41_IDX_DIRECT=0, STRIX_DS41_IDX_CAND_FILTER=0 or STRIX_DS41_ATTN_SEG_HPW=0, separately
- **Measured gain:** Short R1/R6/N8 -2.0/-2.7/-1.0%; 128K -0.8/-1.9/-3.3% (combined)
- **Public evidence:** [Two-node defaults](models/deepseek-v4.1/production-defaults.md)

<a id="ds-exact-decode-launches"></a>

### Exact decode launch and staging options

**Engine:** `deepseek`. **Control:** `STRIX_DS41_TOUCH_BATCH; STRIX_DS41_TRELLIS_ROW_VIEWS; STRIX_DS41_NORM_ILP; STRIX_DS41_R1FUSE_ROUTES; STRIX_DS41_COMPRESS_FAST`. **Default:** on.

Five changes to launches, loads and staging only, never to the arithmetic: a prefetch window's read-ahead touches in one launch (up to 16 spans), strided rows passed straight to the dense-r1 trellis plan instead of a staging copy, the norm kernel's loads gathered before its first add, the router's top-k writing the expert routes directly, and the compressor kernel in fewer instructions (hardware F16 conversion of finite weights, 16-byte latent reads, the next weight step requested ahead).

- **Preconditions:** Two-node decode; TRELLIS_ROW_VIEWS needs the dense_r1 trellis API and applies to multi-row steps.
- **Automatic selection:** All five are on; nothing to select.
- **Fallback notice:** None; `=0` restores the previous form.
- **Exactness evidence:** In-process ABA on both ranks: R1 tokens + logits slice, verify-window tokens and the attention state of every arm equal arm 0's; batch N8 every row's fed/argmax/logits hash and final attention states equal.
- **Off switch:** `=0` on each variable, separately
- **Measured gain:** GPU, two Strix Halo nodes over 2x USB4 Gen3, PerfOpt kernel, production packs; one binary, all five off vs all five on in the same process (rank app --aba 5, batch app --aba 3, first pair discarded): R1 26.94 -> 26.68 ms/token (-0.95 %, paired 95 % interval -0.28..-0.24 ms, 4/4 pairs faster); R6 verify window 51.43 -> 51.08 ms (-0.68 %, 4/4 pairs faster); batch N8 decode 71.19 -> 70.91 ms/step (-0.40 %), wall -1.16 % (2/2 pairs faster); Per option, alone vs off (in-process ABA x4, 3 warm pairs, every arm bitwise on both ranks): TOUCH_BATCH R1 -0.31 % (95 % interval -0.14..-0.03 ms), TRELLIS_ROW_VIEWS R1 -0.08 % (-0.034..-0.009 ms), NORM_ILP R1 -0.35 % (-0.18..-0.01 ms), COMPRESS_FAST R1 -0.34 % and R6 -0.59 % (both intervals below zero), R1FUSE_ROUTES R1 -0.11 % (3/3 pairs faster, interval -0.066..+0.005 ms); R6 not slower for any of them
- **Public evidence:** [Two-node defaults](models/deepseek-v4.1/production-defaults.md)

<a id="ds-trellis"></a>

### Grouped trellis o_a and q_a/KV pair

**Engine:** `deepseek`. **Control:** `STRIX_DS41_TRELLIS_OA_GROUP; STRIX_DS41_TRELLIS_QAKV_PAIR`. **Default:** auto.

Groups o_a projections and submits q_a with KV in one launch.

- **Preconditions:** Production K4 dense / K5 head packs and a dense_r1 build linked to a library exposing dense-r1 and grouped GEMV APIs.
- **Automatic selection:** On for the admitted trellis sites; the production environment selects the packs independently of these scheduling switches.
- **Fallback notice:** Unsupported library/shape admission keeps supported staged forms or rejects an explicit incompatible configuration; there is no single generic decline notice for both adapters.
- **Exactness evidence:** The published two-node gates compare both ranks with the reference: prefill logits, decode token IDs, verify rows and batch rows. Keep the same Q2 experts, dense overlay and trellis packs in both arms. Exactness is against unchanged packs, not the original Q8_0 weights; pack quality has a separate gate.
- **Off switch:** STRIX_DS41_TRELLIS_OA_GROUP=0 or STRIX_DS41_TRELLIS_QAKV_PAIR=0, separately
- **Measured gain:** Combined R1 34.7 -> 31.15 ms (-10.2%); R6 -4.1%; N8 -2.1%
- **Public evidence:** [Two-node defaults](models/deepseek-v4.1/production-defaults.md)

<a id="ds-shared-down"></a>

### Single-launch shared down

**Engine:** `deepseek`. **Control:** `STRIX_DS41_SHARED_DOWN_FUSED`. **Default:** auto.

Replaces staged shared-down submission with one declared fused launch.

- **Preconditions:** All shared-down sites must be K4 [5120,2304] in one context, no shared-expert TP, and the linked library must pass declared-workspace probes for the supported rows.
- **Automatic selection:** Unset means try once at startup; an implicit refusal is retained for the process. Explicit =1 demands admission and throws if it fails.
- **Fallback notice:** Prints ds41 trellis: shared down fused launch not admitted by default (...): old path on implicit refusal; prints shared down as one fused launch ... when admitted. Once used, a later incompatible admission is an error.
- **Exactness evidence:** The published two-node gates compare both ranks with the reference: prefill logits, decode token IDs, verify rows and batch rows. Keep the same Q2 experts, dense overlay and trellis packs in both arms.
- **Off switch:** STRIX_DS41_SHARED_DOWN_FUSED=0
- **Measured gain:** -
- **Public evidence:** [Two-node defaults](models/deepseek-v4.1/production-defaults.md), [startup probe](../src/core/lowprec_hip/ds41_trellis.hip)

<a id="ds-moe7"></a>

### Split gate/up prefill form 7

**Engine:** `deepseek`. **Control:** `STRIX_DS41_MOE_PREFILL`. **Default:** ON.

Uses the qualified split gate/up MoE prefill schedule.

- **Preconditions:** Supported device-prefill expert shapes and quantized formats.
- **Automatic selection:** Default form 7; supported row/format dispatch determines its kernel, with the previous form selected by =0.
- **Fallback notice:** No general decline line for normal kernel selection; invalid geometry still fails the operator validation.
- **Exactness evidence:** The published two-node gates compare both ranks with the reference: prefill logits, decode token IDs, verify rows and batch rows. Keep the same Q2 experts, dense overlay and trellis packs in both arms.
- **Off switch:** STRIX_DS41_MOE_PREFILL=0
- **Measured gain:** -
- **Public evidence:** [Two-node defaults](models/deepseek-v4.1/production-defaults.md)

<a id="ds-defer-decoder"></a>

### Deferred decoder cone of non-final prefill pieces

**Engine:** `deepseek`. **Control:** `STRIX_DS41_DEFER_DECODER`. **Default:** ON.

A prefill piece runs the decoder layers on the cone of rows that the last row's logits, the decode state and the drafter seed need. For a piece that is not the last one, nobody reads those: the next piece's own cone lies inside the next piece, and only the first decoder layer's compressed-KV and index-key entries of every row are read across pieces. The server now runs such a piece with the decoder layers reduced to those entries (no output rows, head or seed) when the next piece's planned cone starts at least one attention window after its first row, there is no prefix-cache insert at the piece's end and no snapshot in it or the next piece. Both ranks agree on the decision before the run, the next piece keeps the planned length, and it checks its own cone before it runs.

- **Preconditions:** Two-node server device prefill of more than one piece, full layer set with the cone.
- **Automatic selection:** On for every non-final piece that meets the conditions above; other pieces run as before.
- **Fallback notice:** None.
- **Exactness evidence:** Bitwise: two-node serve logits and 32 generated ids identical to the published references at 8,399 / 32,499 / 44,699 tokens with the lever on and off, and identical on and off for a 16,500-token prompt whose short last piece is not admitted.
- **Off switch:** STRIX_DS41_DEFER_DECODER=0
- **Measured gain:** Two-node serve TTFT, two GPU turns per arm, one load per arm: 8.30 / 29.90 / 43.07 s off vs 8.19 / 28.92 / 40.51 s on at 8,399 / 32,499 / 44,699 tokens (-3.3 % at 32,499, -5.9 % at 44,699; one piece at 8,399).
- **Public evidence:** [Two-node defaults](models/deepseek-v4.1/production-defaults.md)

<a id="ds-engram-split-read"></a>

### Split Engram read of a prefill piece

**Engine:** `deepseek`. **Control:** `STRIX_DS41_ENGRAM_SPLIT_READ`. **Default:** ON.

A prefill piece reads the Engram rows of all its Engram layers on a thread while the layers before the first Engram layer run. The thread now reads the first Engram layer's rows first and signals them; the first Engram layer waits only for those, and the later Engram layers' rows keep arriving while the layers in between run. Before, the first Engram layer waited for every Engram layer's rows (about 1.5 s for a cold 16,384-row piece, with layer 0 covering about 0.7 s of it).

- **Preconditions:** Device prefill with the overlapped Engram read (the default) and at least two Engram layers.
- **Automatic selection:** On for every prefill run that reads Engram rows.
- **Fallback notice:** None.
- **Exactness evidence:** Bitwise: the same rows land in the same buffer; two-node serve logits and generated ids identical to the published references at 8,399 / 32,499 / 44,699 tokens with the lever on and off.
- **Off switch:** STRIX_DS41_ENGRAM_SPLIT_READ=0
- **Measured gain:** Two-node serve TTFT, two GPU turns in A/B and B/A order, one load per arm: 9.01 / 31.87 / 45.04 s off vs 8.50 / 30.79 / 44.41 s on at 8,399 / 32,499 / 44,699 tokens (-5.6 / -3.4 / -1.4 %).
- **Public evidence:** [Two-node defaults](models/deepseek-v4.1/production-defaults.md)

<a id="ds-engram-lookahead"></a>

### Engram lookahead between prefill pieces

**Engine:** `deepseek`. **Control:** `STRIX_DS41_ENGRAM_LOOKAHEAD`. **Default:** ON.

The server's prefill task names the next piece of its plan before each piece. Once the current piece's own Engram rows are read, a background thread reads this rank's Engram rows of the next piece (same row map and Engram history) through the row reader, whose payload cache then serves the next piece's read from host memory. Before, the GPU waited for that read before the first Engram layer of every piece (about 0.9 s per 16,384-row piece).

- **Preconditions:** Two-node server device prefill of more than one piece; Engram payload cache on (the default).
- **Automatic selection:** On for every piece that has a next piece; a single-piece prompt is unchanged.
- **Fallback notice:** None; a lookahead that does not match the next piece only costs extra reads.
- **Exactness evidence:** Bitwise: the cache returns the same bytes; two-node serve logits and generated ids identical to the published references at 8,399 / 32,499 / 44,699 tokens with the lever on and off.
- **Off switch:** STRIX_DS41_ENGRAM_LOOKAHEAD=0 (STRIX_DS41_ENGRAM_LOOKAHEAD_LOG=1 prints each piece's Engram read and the lookahead read)
- **Measured gain:** Two-node serve TTFT, same GPU turn, one load per arm: 9.66 / 34.53 / 49.13 s with the lever off vs 9.51 / 33.39 / 47.77 s on at 8,399 / 32,499 / 44,699 tokens (-3.3 % at 32,499, -2.8 % at 44,699); payload-cache hits 123,230 -> 1,074,078 with the same disk reads.
- **Public evidence:** [Two-node defaults](models/deepseek-v4.1/production-defaults.md)

<a id="ds-moe-v2"></a>

### Split prefill MoE kernels v2

**Engine:** `deepseek`. **Control:** `STRIX_DS41_PREFILL_MOE_V2; STRIX_DS41_PREFILL_MOE_V2_Q8; STRIX_DS41_PREFILL_MOE_BAND`. **Default:** ON.

IQ2_XXS gate/up and Q2_K down split kernels with the same products, chains, tree and epilogue as forms 7 / 6: each class-wave owns classes q + 8k (tree levels 1-2 in registers, a quarter of the LDS tree exchange; a partial last chunk is balanced across waves and loads only its blocks), two LDS-only barriers per chunk, the Q2_K minimum term as an exact fma chain, permlanes without source copies, weight tiles from two uniform bases with shared 32-bit offsets, and blocks dispatched in bands of 4 batches. The Q8_0 shared expert's gate/up and down (and the Q8_0 x A8 projections on 16-row site routes) run on the same v2 kernels with direct per-lane weight reads (STRIX_DS41_PREFILL_MOE_V2_Q8).

- **Preconditions:** Default form 7, batches of 16 rows, IQ2_XXS gate/up with hidden a multiple of 1024, Q2_K down with width a multiple of 256; Q8_0 gate/up and down.
- **Automatic selection:** On for the eligible split launches; other formats and forms keep their kernels.
- **Fallback notice:** None; ineligible shapes run the form 7 / 6 kernels silently.
- **Exactness evidence:** Bitwise: device prefill expert tests (synthetic incl. empty, 1-row and tail experts, real layer 20, DSpark MTP) with v2 on and off; rank-shaped bench (192 of 384 experts, pieces of 2048/4096/8192 rows) A8 codes, deltas, sums and down vectors identical to the previous kernels; the same for the Q8_0 shared expert (STRIX_DS41_PREFILL_MOE_V2_Q8 on and off). With NaN weight scales or activation deltas (never in valid tensors) every non-NaN result and every NaN position is identical; the payload or sign of a NaN result can differ.
- **Off switch:** STRIX_DS41_PREFILL_MOE_V2=0 (STRIX_DS41_PREFILL_MOE_V2_Q8=0 keeps the Q8_0 split kernels of form 7 / 6) (STRIX_DS41_PREFILL_MOE_BAND=1 keeps batch-fastest order)
- **Measured gain:** Rank-shaped kernel bench (layer 20, interleaved): down -27 / -30 / -30 %, gate/up -4.5 / -6.1 / -7.8 % at 2048 / 4096 / 8192-row pieces. Two-node serve TTFT at 8,399 / 32,499 / 44,699 tokens (one binary, cache off, one load per arm, separate GPU turns): STRIX_DS41_PREFILL_MOE_V2=0 10.42 / 37.29 / 53.35 s vs default 9.80 / 34.70 / 49.09 s (-5.9 / -6.9 / -8.0 %). Q8_0 shared expert (one expert, all rows), v2 vs STRIX_DS41_PREFILL_MOE_V2_Q8=0: gate/up -21 / -20 / -32 %, down -26 / -33 / -40 % at 2048 / 4096 / 8192 rows.
- **Public evidence:** [Prefill MoE kernels](../src/hip_ds41_prefill.hip)

<a id="ds-router-v2"></a>

### Prefill router scores v2

**Engine:** `deepseek`. **Control:** `STRIX_DS41_PREFILL_ROUTER_V2`. **Default:** ON.

The prefill router's scores kernel takes 32 rows x 32 experts per block (a wave 8 rows x 16 experts) and stages x and the router weights 128 elements at a time, issuing the next chunk's 16-byte loads before the current chunk's products; blocks walk the experts first so the blocks of one row tile share its activations in the cache. Each lane still adds the elements l, l + 32, ... of every (row, expert) in ascending order from 0, then the same butterfly and router score: the decode router's chain.

- **Preconditions:** 16-byte aligned activations and router weights and hidden a multiple of 4 (the 16-byte staging, STRIX_DS41_PREFILL_ROUTER_WIDE); otherwise the v1 kernel. Hidden a multiple of 32 is required by every prefill router call.
- **Automatic selection:** On for every prefill router call that admits 16-byte staging.
- **Fallback notice:** None; ineligible views run the v1 kernel silently.
- **Exactness evidence:** Bitwise: prefill router scores, ids and weights of the v2 and v1 kernels equal to the decode router and to the host reference (synthetic 64 experts / 77 rows, 40 experts / hidden 1056 / 33 and 1 rows, real layer 20 at 300 and 8192 rows).
- **Off switch:** STRIX_DS41_PREFILL_ROUTER_V2=0
- **Measured gain:** Router kernel (layer 20 weights, 384 experts, scores + selection, interleaved): 20.71 -> 5.87 ms at 8192 rows (-72 %), 5.26 -> 1.52 ms at 2048, 0.58 -> 0.40 ms at 512. Two-node serve TTFT at 8,399 / 32,499 tokens (one binary, cache off, one load per arm, two GPU turns in opposite arm order): 8.876 / 31.852 s with STRIX_DS41_PREFILL_ROUTER_V2=0 vs 8.707 / 31.373 s default (-1.9 / -1.5 %); logits and generated ids identical.
- **Public evidence:** [Prefill router](../src/hip_ds41_prefill.hip)

<a id="ds-o-a8-fused"></a>

### Attention output A8 from the combine

**Engine:** `deepseek`. **Control:** `STRIX_DS41_PREFILL_O_A8_FUSED`. **Default:** ON.

The exact attention combine already forms the A8 operands of o (int8 codes, deltas and sums per 32 values, enqueue_quantize_a8's arithmetic) from the values it stores; the prefill passes its o operand buffers to the attention calls and skips the separate quantization pass before o_a.

- **Preconditions:** Exact attention or the BF16 flash attention (ds41-attn-bf16flash-v1, the same combine code; not the BF16 hi/lo or FP16 WMMA attention) and A8 o_a operands (not the FP16 fast o_a).
- **Automatic selection:** On for every prefill chunk that meets the preconditions.
- **Fallback notice:** None; other chunks keep the separate pass.
- **Exactness evidence:** Bitwise: device attention tests compare the combine's A8 codes, deltas and sums with enqueue_quantize_a8 of the stored o (and a host model), also with an all-NaN head (deltas NaN in both), and the flash combine's the same way (both head widths, row tails, zero and tiny o, NaN key and head; device fixture compiled, not yet run on a device); a host model of the two wave topologies on adversarial groups; two-node serve (exact attention) logits and generated ids identical with the switch on and off.
- **Off switch:** STRIX_DS41_PREFILL_O_A8_FUSED=0
- **Measured gain:** Two-node serve TTFT at 8,399 / 32,499 tokens (one binary, cache off, one load per arm, default first): 8.883 / 31.251 s with STRIX_DS41_PREFILL_O_A8_FUSED=0 vs 8.767 / 30.886 s default (-1.3 / -1.2 %); logits and generated ids identical.
- **Public evidence:** [Prefill attention site](../src/hip_deepseek41_prefill.hip)

<a id="ds-prefill-o-low-a8"></a>

### Prefill o_low A8 in the o_a epilogue

**Engine:** `deepseek`. **Control:** `STRIX_DS41_PREFILL_O_LOW_A8_FUSED`. **Default:** on.

o_b reads the A8 operands of o_low, the output of o_a. They came from a separate quantize pass over o_low. The dense tall kernels whose blocks own whole 32-output groups now form them in their epilogue: each lane holds the two 16-column halves of its 32-output group in registers, so each half wave reduces its row's group with the quantize kernel's own operations and order.

- **Preconditions:** Device prefill path; o_a on the dense tall forms whose blocks own whole 32-output groups (the default selection).
- **Automatic selection:** On whenever every o-group's dense call takes such a form; otherwise the separate quantize runs as before.
- **Fallback notice:** None.
- **Exactness evidence:** o_low's A8 operands for o_b are formed with the operations of the separate quantize_a8 kernel (the same maximum tree, so all-NaN groups keep a NaN delta): device tests against the same dense form followed by the separate quantize, for every tall form, finite and overflowing (+-Inf, all-NaN) inputs, row and output tails; two-node serve logits and generated ids identical.
- **Off switch:** STRIX_DS41_PREFILL_O_LOW_A8_FUSED=0
- **Measured gain:** Kernel bench at the prefill chunk shape (1024 rows, o_a as one dense call per o-group, three interleaved runs): -3.6 % with 4 o-groups, -4.2 % with 8 o-groups (o_a + quantize). Below the run-to-run spread of a whole two-node prefill.
- **Public evidence:** [Dense prefill kernels](../src/hip_ds41_layer.hip)

<a id="ds-prefill-o-b-one"></a>

### Prefill o_b K-halves in one launch

**Engine:** `deepseek`. **Control:** `STRIX_DS41_PREFILL_O_B_ONE`. **Default:** on.

Without TP attention, o_b runs as two K-halves: h0 into the output, then h1 accumulated by a second launch. From 896-row chunks one launch now does both: each block keeps its h0 sums in registers and adds its h1 sums to them, the order of the second launch's accumulation.

- **Preconditions:** Device prefill path without TP attention (row split); o_b not on FP16; chunks of at least 896 rows.
- **Automatic selection:** On for chunks of at least 896 rows; smaller chunks keep the two launches (faster there).
- **Fallback notice:** None.
- **Exactness evidence:** Every non-NaN output bitwise equal to the two launches (h0, then h1 accumulated) and NaN where they give NaN; when both K-halves are NaN, which NaN payload survives follows the compiler's operand order inside the kernel. Device tests at 900 / 1030 rows with row and output tails; special activation deltas (+0, subnormal, overflowing, infinite) in either K-half or both, without and with NaNs of different payloads; two-node serve logits and generated ids identical at 1,999 / 8,399 / 32,499 tokens.
- **Off switch:** STRIX_DS41_PREFILL_O_B_ONE=0
- **Measured gain:** Kernel bench (2 x 2 tall form, 5120 outputs): -2 % at 896 rows, -5..-7 % at 1024 rows. Two-node serve TTFT at 8,399 / 32,499 tokens (one binary, cache off, one load per arm, two GPU turns in alternating arm order): 8.069 / 27.41 s with STRIX_DS41_PREFILL_O_B_ONE=0 vs 7.935 / 27.18 s default (-1.7 / -0.8 %).
- **Public evidence:** [Dense prefill kernels](../src/hip_ds41_layer.hip)

<a id="ds-fast-moe-down-rows"></a>

### FAST MoE down row groups

**Engine:** `deepseek`. **Control:** `STRIX_DS41_FAST_MOE_DOWN_ROWS`. **Default:** 32 (with `STRIX_DS41_FAST_MOE=1`).

The FAST relaxed MoE down kernel takes row groups of up to 32 rows of one expert instead of 64: half the accumulators and staged activations per thread, so it compiles without register spills. Each output's terms keep their order; only the grouping of rows into blocks changes.

- **Preconditions:** STRIX_DS41_FAST_MOE=1 (--profile fast) and route batches of at most 32 rows.
- **Automatic selection:** On whenever the FAST relaxed down kernel runs on batches of at most 32 rows.
- **Fallback notice:** None.
- **Exactness evidence:** The FAST relaxed MoE down outputs are bitwise identical for 32- and 64-row groups: rank-shaped bench (layer 20, 2048 / 4096 / 8192 rows) A8 codes, deltas, sums and raw down vectors; two-node serve logits and generated ids under --profile fast. The FAST identity itself is unchanged.
- **Off switch:** STRIX_DS41_FAST_MOE_DOWN_ROWS=64
- **Measured gain:** FAST relaxed down kernel -23 / -16 / -14 % at 2048 / 4096 / 8192 rows (32-row groups compile without the ~69 spilled VGPRs of 64-row groups). Two-node serve TTFT with STRIX_DS41_FAST_MOE=1 at 8,399 / 32,499 tokens (one binary, cache off, one load per arm, four GPU turns in alternating arm order): 7.863 / 27.509 s with STRIX_DS41_FAST_MOE_DOWN_ROWS=64 vs 7.533 / 27.077 s default (-4.2 / -1.6 %).
- **Public evidence:** [FAST relaxed MoE kernels](../src/hip_ds41_prefill_relaxed.inl)

<a id="ds-prefill-hc-fuse"></a>

### Prefill hyper-connection fusion

**Engine:** `deepseek`. **Control:** `STRIX_DS41_PREFILL_HC_FUSE`. **Default:** on.

Prefill moved the 4-copy FP32 hyper-connection stream through separate passes: the expansion after each sublayer, the next site's mixes, the collapse into a row buffer and the RMSNorm of that buffer. Now each expansion also computes the next site's mixes from the values it stores (the hyper-connection site kernel), and each site's RMSNorm reads the collapse straight from the stream. Every value is formed by the same operations in the same order.

- **Preconditions:** Device prefill path.
- **Automatic selection:** On for every prefill call.
- **Fallback notice:** None.
- **Exactness evidence:** Same kernels' arithmetic: the expanded stream, the next site's mixes, the collapsed and normalised rows and their A8 / FP16 copies are bitwise identical to the separate expansion, mix, collapse and RMSNorm passes. Two-node serve logits and generated ids identical at 1,999 / 8,399 / 32,499 tokens.
- **Off switch:** STRIX_DS41_PREFILL_HC_FUSE=0
- **Measured gain:** Removes a read of the 4-copy FP32 stream at each sublayer boundary (not across an Engram layer's inject or a change of the output rows) and the collapsed-row write + read at both sites. Two-node serve TTFT at 8,399 / 32,499 tokens (one binary, cache off, one load per arm, two GPU turns in alternating arm order): 8.238 / 29.481 s with STRIX_DS41_PREFILL_HC_FUSE=0 vs 8.009 / 28.000 s default (-2.8 / -5.0 %).
- **Public evidence:** [Prefill hyper-connection sites](../src/hip_deepseek41_prefill.hip)

<a id="ds-prefill-hc-collapse"></a>

### Prefill hyper-connection collapse with the expansion

**Engine:** `deepseek`. **Control:** `STRIX_DS41_PREFILL_HC_COLLAPSE`. **Default:** on (with `STRIX_DS41_PREFILL_HC_FUSE`).

The collapse that feeds a site's RMSNorm uses the mixes of the expansion just before it. The fused expansion therefore takes the same hidden chunk of all four copies in one block, keeps the collapse of the values it stores, and writes the collapsed rows; the site's RMSNorm then reads those rows instead of the 4-copy stream. Every value is formed by the same operations in the same order.

- **Preconditions:** Device prefill path with STRIX_DS41_PREFILL_HC_FUSE on; boundaries whose expansion is fused with the next mixes and whose next site starts at the same row.
- **Automatic selection:** On at every such boundary.
- **Fallback notice:** None.
- **Exactness evidence:** The collapsed rows are formed with the same operations in the same order as the separate collapse: device tests against the separate expansion, mix and collapse kernels (row tiles 1-4, incomplete tiles, signed zeros, subnormals, infinities and NaNs) are bitwise equal; two-node serve logits and generated ids identical at 1,999 / 8,399 / 32,499 tokens in every arm.
- **Off switch:** STRIX_DS41_PREFILL_HC_COLLAPSE=0
- **Measured gain:** The next site's RMSNorm reads the 20 KB collapsed row instead of the 80 KB 4-copy stream. Two-node serve TTFT at 8,399 / 32,499 tokens (one binary, cache off, one load per arm, four GPU turns in alternating arm order): 8.008 / 28.017 s with STRIX_DS41_PREFILL_HC_COLLAPSE=0 vs 7.996 / 27.809 s default (-0.2 / -0.7 %, 32,499 tokens faster in 3 of 4 turns).
- **Public evidence:** [Hyper-connection site kernels](../src/hip_ds41_layer.hip)

<a id="ds-fast-moe-order"></a>

### FAST MoE block order

**Engine:** `deepseek`. **Control:** `STRIX_DS41_FAST_MOE_ORDER`. **Default:** ON (with `STRIX_DS41_FAST_MOE=1`).

The FAST relaxed MoE kernels (gate/up and down, `--profile fast`) are launched with the output blocks fastest, so the output blocks of one row group run together and reuse its activations and its expert's weight slabs from the cache instead of re-reading them for every output block. Only the block order changes.

- **Preconditions:** STRIX_DS41_FAST_MOE=1 (--profile fast) and at most 65,535 route batches per call (else the batch-fastest order).
- **Automatic selection:** On whenever the FAST relaxed MoE kernels run.
- **Fallback notice:** None.
- **Exactness evidence:** The FAST relaxed MoE kernels' outputs are bitwise identical in both block orders: rank-shaped bench (layer 20, 2048 / 4096 / 8192 rows) A8 codes, deltas, sums and raw down vectors, and two-node serve logits and generated ids under --profile fast. The FAST identity itself is unchanged.
- **Off switch:** STRIX_DS41_FAST_MOE_ORDER=0
- **Measured gain:** Two-node serve TTFT with STRIX_DS41_FAST_MOE=1 at 8,399 / 32,499 tokens (one binary, cache off, one load per arm, two GPU turns in opposite arm order): 8.279 / 28.34 s with STRIX_DS41_FAST_MOE_ORDER=0 vs 8.107 / 27.65 s default (-2.1 / -2.4 %). Rank-shaped kernel bench: -2..-4 %.
- **Public evidence:** [FAST relaxed MoE kernels](../src/hip_ds41_prefill_relaxed.inl)

<a id="ds-dense"></a>

### Exact dense prefill selector

**Engine:** `deepseek`. **Control:** `STRIX_DS41_DENSE_SELECT`. **Default:** auto.

Enables q_b/o_a dense sites and selects an exact form per call without enabling approximate dense arithmetic.

- **Preconditions:** Exact dense prefill, supported site geometry; approximate FP16 dense and BF16 attention remain separate opt-ins.
- **Automatic selection:** On unless the value is exactly 0. At exact calls with v.tall=0 it requests the auto form; explicit nonzero form settings and approximate FP16 calls keep their configured paths.
- **Fallback notice:** No general decline log; unsupported exact shapes keep the compatible form. Optional FP16 requests without the build backend fail with FP16 dense prefill requires the hipBLASLt backend.
- **Exactness evidence:** The published two-node gates compare both ranks with the reference: prefill logits, decode token IDs, verify rows and batch rows. Keep the same Q2 experts, dense overlay and trellis packs in both arms.
- **Off switch:** STRIX_DS41_DENSE_SELECT=0 restores loaded STRIX_DS41_DENSE_TALL / STRIX_DS41_PREFILL_DENSE_SITES configuration
- **Measured gain:** -
- **Public evidence:** [Two-node defaults](models/deepseek-v4.1/production-defaults.md), [selector](../src/hip_deepseek41_prefill.hip)

<a id="ds-attention"></a>

### Attention fold, live chunks and F16 tiles

**Engine:** `deepseek`. **Control:** `STRIX_DS41_ATTN_WINDOW_FOLD; STRIX_DS41_ATTN_LIVE_CHUNKS; STRIX_DS41_ATTN_TILE_F16`. **Default:** auto.

Folds window state work, schedules live chunks and stores eligible attention tiles in half precision while preserving the qualified arithmetic.

- **Preconditions:** Valid attention ring/KV views and supported window rows; half tiles apply only at one or two heads per wave.
- **Automatic selection:** All three default on. Four-heads-per-wave kernels keep the non-half tile because the half form exceeds the register file.
- **Fallback notice:** Unsupported half geometry uses the non-half kernel silently. Invalid folded KV/ring geometry throws ds41 attention: window fold needs kv, kv_norm and ring_out == ring together, at most kMaxRows rows.
- **Exactness evidence:** The published two-node gates compare both ranks with the reference: prefill logits, decode token IDs, verify rows and batch rows. Keep the same Q2 experts, dense overlay and trellis packs in both arms.
- **Off switch:** STRIX_DS41_ATTN_WINDOW_FOLD=0, STRIX_DS41_ATTN_LIVE_CHUNKS=0 or STRIX_DS41_ATTN_TILE_F16=0, separately
- **Measured gain:** -
- **Public evidence:** [Two-node defaults](models/deepseek-v4.1/production-defaults.md)

<a id="ds-attn-swizzle"></a>

### Attention LDS swizzle

**Engine:** `deepseek`. **Control:** `STRIX_DS41_ATTN_LDS_SWIZZLE`. **Default:** on.

The f32 attention tiles (the 4-heads-per-wave tile and the f16 kernels' f32 fallback tiles) permute their 16-byte LDS vectors with an involutive map applied to stores and reads; the f16 tile choice is unchanged.

- **Preconditions:** Packed-attention HIP kernels without the window fold (the fold keeps the unpermuted kernels).
- **Automatic selection:** On for every eligible launch, single and segmented.
- **Fallback notice:** Folded launches use the unpermuted kernels silently.
- **Exactness evidence:** Bitwise: same values, dot products, softmax, reductions and chunk combination order; HIP attention device tests with the swizzle and the f16 tile off and on; two-node in-process ABA identical on both ranks (R1 tokens + logits slice, window tokens, attention state; batch N8 fed / argmax / logits per row, final attention states).
- **Off switch:** STRIX_DS41_ATTN_LDS_SWIZZLE=0
- **Measured gain:** Two-node in-process ABA, swizzle with the f16 tile vs the f16 tile alone: R6 -0.20 % (3/4 pairs faster), R1 neutral, batch N8 decode -0.04 % / -0.40 % in two turns.
- **Public evidence:** [Exact memory options](ds41-exact-memory-options.md), [two-node defaults](models/deepseek-v4.1/production-defaults.md)

<a id="ds-attn-lean"></a>

### Attention lean chunk kernel

**Engine:** `deepseek`. **Control:** `STRIX_DS41_ATTN_LEAN`. **Default:** 3.

The packed-attention chunk kernels run the same operations in the same order with fewer instructions. Level 1: the
softmax exponentials use selects instead of branches over the same polynomial, the running sum is taken in the PV loop
in the same key order, and the PV loop is split at key 8. Level 2 also dequantises the key tile through f16
bit patterns and one fused multiply per value, which rounds the same real product once; a key part with a NaN code or
a scale outside the exact range uses the previous code. Level 3 (default) also reads each lane's QK keys in a
lane-permuted order so the transposed butterfly needs no selects (every addition keeps its own + partner operand
order), runs the 4-heads-per-wave QK half tile as one fixed-register asm block in which every FMA pair dual-issues
(the same per-lane chains, generated by tools/gen_ds41_qk_asm.py), addresses each PV key once, skips the rescale when
the running max holds (its factor is exactly 1), and evaluates each (head, key) probability once from the quad
lane-0 floats the previous form used.

- **Preconditions:** Packed-attention HIP chunk kernels (prefill windows, decode, verify and batch segments).
- **Automatic selection:** On for every launch.
- **Fallback notice:** None; parts outside the exact range use the previous dequantisation silently.
- **Exactness evidence:** Bitwise: HIP attention device tests against the host reference with the default level, and levels 1, 2 and 3 byte-equal to level 0 on prefill-shaped calls (four streams, every E4M3/E2M1 code and scale byte, early positions, window-only and compressed layers, A8 combine, every tile choice).
- **Off switch:** STRIX_DS41_ATTN_LEAN=0 (STRIX_DS41_ATTN_LEAN=1 keeps the previous dequantisation, =2 the previous QK, softmax and PV)
- **Measured gain:** Level 2 (previous default): Two-node serve TTFT at 8,399 / 32,499 / 44,699 tokens (one binary, cache off, one load per arm, separate GPU turns): STRIX_DS41_ATTN_LEAN=0 9.99 / 35.20 / 50.29 s vs default 9.80 / 34.70 / 49.09 s (-1.9 / -1.4 / -2.4 %); prefill window bench -11.8 % (32 heads) / -13.5 % (64 heads) per 8-row window. Level 3 vs level 2, prefill window bench (8-row windows, 640 keys): -7.0 % (32 heads) / -9.2 % (64 heads), window-only -24 % (32 heads), 64-row windows -7 / -9 %.
- **Public evidence:** [Two-node defaults](models/deepseek-v4.1/production-defaults.md)

<a id="ds-attn-wave-cap"></a>

### Attention wave cap for lean 3 chunk calls

**Engine:** `deepseek`. **Control:** `STRIX_DS41_ATTN_WAVE_CAP`. **Default:** on.

The lean 3 fixed-register QK block keeps 243 vector registers in the 4-heads-per-wave chunk kernel, and on gfx1151
that is five waves per SIMD. The capped instantiation compiles the same kernel with a six-waves-per-SIMD hint (240
registers, no spills, measured on this target and toolchain), so the sixth wave slot stays usable. It is selected per
call where it pays: lean 3 at four heads per wave with compressed keys or 64 heads. 32-head window-only calls keep the
uncapped build, which measured faster there; a segment launch caps only when every view qualifies.

- **Preconditions:** HIP chunk kernels at lean 3, four heads per wave, compressed keys (index selection) or 64 heads.
- **Automatic selection:** On for every qualifying call; the predicate covers segment launches conservatively (all views must qualify).
- **Fallback notice:** None.
- **Exactness evidence:** Bitwise: the same source, one instantiation compiled with an occupancy hint. HIP attention device tests compare lean 3 with the cap on and off against the lean 0 bytes (output, A8 and ticket bytes, adversarial inputs) and the full attention suite passes. Two-node serve at 1,999 / 8,399 / 32,499 tokens, cap on vs off in both orders: logits digests (34e831d144b7ca5f / c8cea8a7482dd80a / e5c6bb49b1d5d8b3) and generated ids identical.
- **Off switch:** STRIX_DS41_ATTN_WAVE_CAP=0
- **Measured gain:** Prefill window bench (8-row windows, 640 keys, cap vs the same lean 3 uncapped): -12.6 % (32 heads, compressed keys) / -10.3 % (64 heads) per 8-row window, -11.3 % (64 heads, positions 1000), -13.8 % on 64-row windows (64 heads). Two-node serve TTFT at 1,999 / 8,399 / 32,499 tokens (one binary, cache off, one load per arm, two GPU turns in alternating arm order, mean of the two orders): 2.722 / 8.004 / 27.568 s with STRIX_DS41_ATTN_WAVE_CAP=0 vs 2.712 / 7.921 / 27.503 s default (-0.4 / -1.0 / -0.2 %; the arm order moved single runs by up to 1.5 % at 32K). Attention is a small share of the pair prefill, so the serve gain is a fraction of the per-dispatch one.
- **Public evidence:** [Attention lean chunk kernel](#ds-attn-lean)

<a id="ds-warm"></a>

### Server warm-up and DSpark calibration

**Engine:** `deepseek`. **Control:** `STRIX_DS41_SERVE_WARM; STRIX_DS41_DSPARK_CALIB`. **Default:** auto.

Warms supported serving paths before READY and prices the speculative controller on actual device costs.

- **Preconditions:** Non-split serving with dummy KV slots available; DSpark calibration requires the drafter.
- **Automatic selection:** Warm-up is on; calibration follows warm-up outside split decode, with explicit =0/=1 overrides. Split decode skips local decode warm-up.
- **Fallback notice:** If implicit warm-up cannot reserve dummy slots it prints rank ...: warm-up skipped: the KV pool has no room for ... . Explicit SERVE_WARM=1 instead fails when they do not fit.
- **Exactness evidence:** The published two-node gates compare both ranks with the reference: prefill logits, decode token IDs, verify rows and batch rows. Keep the same Q2 experts, dense overlay and trellis packs in both arms. The warmed-server campaign compared all 64 request token sequences in each run.
- **Off switch:** STRIX_DS41_SERVE_WARM=0 or STRIX_DS41_DSPARK_CALIB=0, separately
- **Measured gain:** Combined two-node build: warmed C1 43.58 -> 48.00 tok/s (+9.9%); not isolated attribution
- **Public evidence:** [Two-node defaults](models/deepseek-v4.1/production-defaults.md)

<a id="ds-observation"></a>

### Bounded serving observation

**Engine:** `deepseek`. **Control:** `STRIX_SERVE_OBSERVE_EXPIRY_S`. **Default:** 60 seconds.

Expire an armed detailed serving observation after a bounded interval.

- **Preconditions:** Serve app with an observation arming/renewal request.
- **Automatic selection:** An arming request starts the 60-second lease; metrics and detailed status requests renew it.
- **Fallback notice:** Expiry stops the observation; it does not change inference dispatch or model state.
- **Exactness evidence:** Observation lifetime changes no arithmetic or committed tokens; inference reference gates remain required.
- **Off switch:** STRIX_SERVE_OBSERVE_EXPIRY_S=0 keeps observation armed until exit
- **Measured gain:** No isolated measurement

<a id="product-profiles-pair"></a>

### Product profiles (pair)

`--profile default|fast|quality` selects the product policy of the two-node DeepSeek apps
(`strix-deepseek41-rank`, `-batch`, `-prefill`, `-serve`); both ranks must run the same profile (checked at startup: a mismatch stops both ranks with one message naming both profiles).
It resolves before the [production defaults](models/deepseek-v4.1/production-defaults.md), one row per option in the
[profile table](../include/strix/deepseek41_pair_profile_table.hpp). `default` exports nothing: the resolution, the
arguments and every exact default are those of the plain invocation. `fast` applies every ready row; its two
bit-changing options (FP16 sparse attention, relaxed MoE epilogue) are pending, so the builtin keeps running, each
appears with its target in `profile.pending` and prints one stderr line. `quality` has no quality pack: it runs
default settings and says so. Pending rows never refuse.

Explicit environment variables override the profile and are recorded as explicit or off. `--allow-pending` /
`STRIX_DS41_PROFILE_ALLOW_PENDING=1` applies pending rows whose code is in the build (none today), stamped
`unqualified: <rows>`. `--print-effective-config` prints `profile ...` lines right after the `app` line; every app
prints a `profile {...}` receipt line on stderr; the serve also reports it in its capabilities (`profile`).

## DeepSeek RTX PRO standalone

Use the [standalone run command and required fixtures](models/deepseek-v4.1/rtx-standalone.md#run-and-persistent-worker).
`strix-cuda-ds41-replica MODEL.gguf --print-config` inspects resolved JSON before CUDA, model or fixture reads;
small prior/pruning/residency files may still be read. Defaults target the standalone Q2 GGUF/Q8_0 identity.
`--baseline` restores reference forms at that argument; later explicit flags win. `STRIX_DS41_RTX_BASELINE=1`
applies before all argv. Baseline also restores 96 host spares, 4 pressure spares, inferred row capacity,
run controller scope, full draft vocabulary, serial load unless explicitly set, and the old arena rule.
Normal defaults use 48 host spares, 8 pressure spares, 6 rows; arena is 74.8 GiB with keep-64, 76.5 with keep-32,
71.5 with full drafter, 80 without. Explicit arena size wins; host allocation is capped at 68 GiB with a 6 GiB margin.

Every RTX item uses the replica's exact0/pressure/exact8/wforce0/spec0/exact0 and plain/speculative/plain chat gates:
at least 64 compared steps, matched == compared, gate pass, canonical position/state digest equal, complete chat
vectors equal; pressure must exercise bank/resurrection/mid-step collection. Pruning/controller/vocabulary can
change acceptance, not committed target-greedy tokens. Compare within one load where supported (load spread ~10%).

<a id="qwen27-cuda-decode-attn-row-share"></a>

### Qwen 27B CUDA: decode attention walks the K/V cache once per kv head for several rows

**Engine:** `qwen` (27B dense, CUDA: `strix-cuda-qwen35-spec`, `strix-cuda-qwen35-decode`). **Control:**
`STRIX_DECODE_ATTN_ROW_SHARE` (default 1, the same switch as the HIP form). **Home:** shared (CUDA backend core
`src/cuda_core/attention/attention.cu`, walk tables `include/strix/cuda_core/attention_row_walk.hpp`, plan
`include/strix/attn_row_share.hpp`, the same plan and device-table registry as the HIP side).

- Verify and draft rows of one kv head are grouped in walks; a walk loads each K (scores) and V (values) position once
  for all its (row, q head) pairs. Per pair the operations and their order are the one-row form's (rounded multiply
  then add per lane, the same butterfly and block-sum trees, the same running maxima), so scratch and output bits do
  not depend on the walk.
- The q heads of a kv head run as independent chains in one basic block; values keep the walk's weights transposed
  (one 128-bit broadcast per four pairs). Shared walks run as a persistent item loop on two resident waves, so no
  block is launched without work.
- The walk length per active chunk count comes from the shared plan with the launch's occupancy floor, capped by the
  device's measured table in the shared registry (`dense_decode_tables`, beside the HIP tables); one row, a short
  prefix or the off switch run the one-row grid (one row per block, chunk fastest).
- Devices: the automatic walk runs on measured (device, head shape) keys only: `sm_120` with 188 SMs (RTX PRO 6000
  Blackwell), 24 q / 4 kv heads, Dim 256. Any other CUDA device or head shape keeps the one-row grid, as the HIP side
  keeps its main schedule; a new device is enabled by adding its measured table. Every mode gives the same bits.
- The kernel bodies (independent head chains, transposed weights, value batch 16, two blocks per SM) replace the
  previous ones in every mode, rows 1 included; the switch selects the walk, not the previous kernels.

- **Preconditions:** CUDA decode attention through `cuda_core::attention_decode` (Qwen 27B dense verify, draft and
  plain steps) with more than one row.
- **Fallback:** the one-row grid, silently: the walk is a pure schedule choice.
- **Exactness evidence:** EXACT, bitwise. Device test against the frozen one-row kernels: 19 long cases (rows 1 / 2 /
  3 / 4 / 5 / 7 / 12 / 13 / 16 at about 1K, 33K and 131K positions) x modes off / automatic / all, plus short
  schedule cases at group widths 4 / 6 / 8: scratch (scores, chunk maxima, denominators, partials) and output equal.
  Host test: every (chunk, kv head, walk) item exactly once for any persistent grid size.
- **Off switch:** STRIX_DECODE_ATTN_ROW_SHARE=0 (one row per block in the current kernels).
- **Measured gain:** kernel bench (one attention call, 24 q / 4 kv heads, Dim 256, RTX PRO 6000 Blackwell at 600 W;
  automatic / off ms in the same binary): 1K rows 12 0.045 / 0.124; 32K rows 12 0.528 / 0.699; 131K rows 8 1.61 /
  2.86, rows 12 2.15 / 4.31, rows 16 3.33 / 5.75; rows 1 equal. Model (Qwen 27B dense NVFP4, spec arm sub15d, one
  run per arm): short code x 300, automatic 271.99 tok/s, ids equal to the serial reference; 28K code x 400, off
  173.09 -> automatic 176.96 tok/s (verify 19.78 -> 19.26 ms per step); these two measure the switch only. Against the
  previous kernels (the bench's frozen copy of them, same binary): every cell with 2-16 rows at 1K / 8K / 32K / 131K
  takes at most 0.442 of their time (automatic / off at most 0.934). Model against a build of the previous kernels,
  28K x 400 tokens, one run per arm, token ids equal: code 121.54 -> 176.56 tok/s (verify 28.84 -> 19.30 ms per step),
  reasoning 130.54 -> 194.64, prose 101.29 -> 135.84.

<a id="qwen27-cuda-mtp-kv-catchup"></a>

### Qwen 27B CUDA spec: K/V-only MTP catch-up

**Engine:** `qwen-rtx` (27B dense, CUDA: `strix-cuda-qwen35-spec`). **Control:** `--mtp-catchup kv|full`. **Default:**
`kv` where the engine has the hook. **Home:** shared (host spec layer `include/strix/spec/mtp/mtp_chain.hpp`: the
`MtpKvEngine` concept and the catch-up policy); the CUDA Qwen adapter supplies `mtp_kv` (`src/qwen35/cuda/engine.cu`).

- The MTP chain catches up on committed positions lazily. A catch-up chunk whose block output and draft are never read
  needs only the MTP layer's K/V; with the hook it issues the same K and V projections, in the same order and with the
  same operands, and skips q, attention, o_proj, MLP, the MTP norm and the head. K/V bits and drafts are unchanged.
- Engines without `mtp_kv` are unchanged (concept + `if constexpr`). HIP runs the same shared chain and adopts the
  form by adding `mtp_kv` to its adapter.
- Measured (EXACT, RTX PRO 6000 Blackwell, 28,187-token prompt, `--prefill-route large`, one pair): ids, steps and the
  k histogram equal to `full`; MTP feed 1.960 s -> 0.091 s; decode unchanged (121.78 vs 121.39 tok/s).
  Not yet measured: the default `windows` prompt route.
- **Off switch:** `--mtp-catchup full`.

<a id="rtx-kernels"></a>

### Decode kernel bundle

**Engine:** `deepseek-rtx`. **Control:** `--dsrtxk`. **Default:** ON.

Router, projection/fork, MoE, attention and norm decode kernels.

- **Preconditions:** Admitted Q2/Q8 standalone model and supported CUDA shapes.
- **Automatic selection:** Default bundle on; explicit member flags can override.
- **Fallback notice:** Supported shapes use optimized forms; incompatible explicit requests retain validation.
- **Exactness evidence:** Replica gate pass, complete target-greedy token vectors and canonical state/position digests equal within the standalone Q2/Q8 identity; pressure and forced-window gates cover committed-prefix state.
- **Off switch:** --dsrtxk-off
- **Measured gain:** All-hit 12.62 -> 10.50 ms/token; full loop 5.8-10.8%
- **Implementation / evidence:** [Standalone defaults and gates](models/deepseek-v4.1/rtx-standalone.md#optimizations-default-on-and-off-switches)

<a id="rtx-fusions"></a>

### HC and shared-expert fusions

**Engine:** `deepseek-rtx`. **Control:** `--fuse`. **Default:** ON.

Fuse compatible HC/shared-expert work.

- **Preconditions:** Supported standalone sites and shapes.
- **Automatic selection:** On independently of decode bundle.
- **Fallback notice:** Unsupported shapes retain supported exact dispatch; invalid explicit combinations fail.
- **Exactness evidence:** Replica gate pass, complete target-greedy token vectors and canonical state/position digests equal within the standalone Q2/Q8 identity; pressure and forced-window gates cover committed-prefix state.
- **Off switch:** --fuse-off
- **Measured gain:** Included in decode qualification; not isolated
- **Implementation / evidence:** [Standalone defaults and gates](models/deepseek-v4.1/rtx-standalone.md#optimizations-default-on-and-off-switches)

<a id="rtx-records"></a>

### Deferred step records

**Engine:** `deepseek-rtx`. **Control:** `--records-deferred`. **Default:** ON.

Move step records off the critical path.

- **Preconditions:** Replica step/qualification recording.
- **Automatic selection:** Deferred unless explicitly inline.
- **Fallback notice:** No refusal notice; inline is an explicit order choice.
- **Exactness evidence:** Replica gate pass, complete target-greedy token vectors and canonical state/position digests equal within the standalone Q2/Q8 identity; pressure and forced-window gates cover committed-prefix state.
- **Off switch:** --records-inline
- **Measured gain:** Qualified; no isolated measurement
- **Implementation / evidence:** [Standalone defaults and gates](models/deepseek-v4.1/rtx-standalone.md#optimizations-default-on-and-off-switches)

<a id="rtx-router"></a>

### Router form 2

**Engine:** `deepseek-rtx`. **Control:** `--router-pf`. **Default:** ON.

Use form 2 router.

- **Preconditions:** Supported router rows 1-8.
- **Automatic selection:** Default form 2 in decode configuration.
- **Fallback notice:** Shape dispatch keeps a supported exact form; no general decline notice.
- **Exactness evidence:** Replica gate pass, complete target-greedy token vectors and canonical state/position digests equal within the standalone Q2/Q8 identity; pressure and forced-window gates cover committed-prefix state.
- **Off switch:** --router-pf0
- **Measured gain:** R1 17.3 -> 15.4 us; eight-layer device time -0.5%
- **Implementation / evidence:** [Standalone defaults and gates](models/deepseek-v4.1/rtx-standalone.md#optimizations-default-on-and-off-switches)

<a id="rtx-qakv"></a>

### QA/KV split 1

**Engine:** `deepseek-rtx`. **Control:** `--qakv-s1`. **Default:** ON.

Use split-1 query/KV scheduling.

- **Preconditions:** Supported query/KV geometry.
- **Automatic selection:** Default split 1.
- **Fallback notice:** Supported exact dispatch retained outside specialized geometry.
- **Exactness evidence:** Replica gate pass, complete target-greedy token vectors and canonical state/position digests equal within the standalone Q2/Q8 identity; pressure and forced-window gates cover committed-prefix state.
- **Off switch:** --qakv-auto
- **Measured gain:** Eight-layer device time -1.54 to -1.94%
- **Implementation / evidence:** [Standalone defaults and gates](models/deepseek-v4.1/rtx-standalone.md#optimizations-default-on-and-off-switches)

<a id="rtx-q8"></a>

### Compact Q8 R1

**Engine:** `deepseek-rtx`. **Control:** `--q8-r1`. **Default:** ON.

Use compact single-row kernel without padding.

- **Preconditions:** Supported Q8 single-row shapes.
- **Automatic selection:** Use compact form when admitted.
- **Fallback notice:** One-time notice for shapes requiring the generic exact Q8 kernel.
- **Exactness evidence:** Replica gate pass, complete target-greedy token vectors and canonical state/position digests equal within the standalone Q2/Q8 identity; pressure and forced-window gates cover committed-prefix state.
- **Off switch:** --q8-r1-off; --q8-r1-pad selects padded form
- **Measured gain:** Eight-layer device time -0.80 / -0.53%
- **Implementation / evidence:** [Standalone defaults and gates](models/deepseek-v4.1/rtx-standalone.md#optimizations-default-on-and-off-switches)

<a id="rtx-pruning"></a>

### Keep-64 drafter pruning

**Engine:** `deepseek-rtx`. **Control:** `--draft-keep 64`. **Default:** ON.

Keep most-used 64 experts per stage.

- **Preconditions:** DSpark drafter with built-in expert ranking.
- **Automatic selection:** Default keep count 64.
- **Fallback notice:** Absent drafter makes pruning irrelevant; explicit unsupported configurations fail validation.
- **Exactness evidence:** Replica gate pass, complete target-greedy token vectors and canonical state/position digests equal within the standalone Q2/Q8 identity; pressure and forced-window gates cover committed-prefix state.
- **Off switch:** --draft-keep 0
- **Measured gain:** Code +16% with a four-row window
- **Implementation / evidence:** [Standalone defaults and gates](models/deepseek-v4.1/rtx-standalone.md#optimizations-default-on-and-off-switches)

<a id="rtx-controller"></a>

### Warm controller prior, costs and scope

**Engine:** `deepseek-rtx`. **Control:** `--controller-prior; --controller-costs; --controller-scope`. **Default:** warm, chat scope.

Seed built-in survival prior/costs; disable exploration and cost learning.

- **Preconditions:** Speculative phase with compatible drafter.
- **Automatic selection:** Built-in keep-64 prior and seeded costs, reset at chat scope.
- **Fallback notice:** Explicit none removes prior/costs; no universal decline line.
- **Exactness evidence:** Replica gate pass, complete target-greedy token vectors and canonical state/position digests equal within the standalone Q2/Q8 identity; pressure and forced-window gates cover committed-prefix state.
- **Off switch:** --controller-prior none removes prior and implicit costs; --controller-costs none removes costs alone; --controller-scope run restores run scope
- **Measured gain:** Qualified; no isolated measurement
- **Implementation / evidence:** [Standalone defaults and gates](models/deepseek-v4.1/rtx-standalone.md#optimizations-default-on-and-off-switches)

<a id="rtx-writeback"></a>

### Deferred write-backs

**Engine:** `deepseek-rtx`. **Control:** `--wb-defer`. **Default:** ON.

Schedule bounded write-backs away from demand work.

- **Preconditions:** Exclusive VRAM/pinned-host tierstream cache and spare capacity.
- **Automatic selection:** On in normal replica defaults.
- **Fallback notice:** Cache pressure follows demand/collection protocol; setup errors fail.
- **Exactness evidence:** Replica gate pass, complete target-greedy token vectors and canonical state/position digests equal within the standalone Q2/Q8 identity; pressure and forced-window gates cover committed-prefix state.
- **Off switch:** --no-wb-defer
- **Measured gain:** Qualified; no isolated measurement
- **Implementation / evidence:** [Standalone defaults and gates](models/deepseek-v4.1/rtx-standalone.md#optimizations-default-on-and-off-switches)

<a id="rtx-engram"></a>

### Host Engram record cache

**Engine:** `deepseek-rtx`. **Control:** `--engram-cache-mb 512`. **Default:** ON.

Retain identical record bytes in bounded host RAM.

- **Preconditions:** 512 MiB host cache capacity.
- **Automatic selection:** Cache hits reuse bytes; misses read backing storage.
- **Fallback notice:** Misses read normally without a decline notice.
- **Exactness evidence:** Replica gate pass, complete target-greedy token vectors and canonical state/position digests equal within the standalone Q2/Q8 identity; pressure and forced-window gates cover committed-prefix state.
- **Off switch:** --engram-cache-mb 0
- **Measured gain:** Avoids repeated storage stalls; no isolated throughput measurement
- **Implementation / evidence:** [Standalone defaults and gates](models/deepseek-v4.1/rtx-standalone.md#optimizations-default-on-and-off-switches)

<a id="rtx-load"></a>

### Pipelined cold load

**Engine:** `deepseek-rtx`. **Control:** `DG_LOAD_SERIAL`. **Default:** ON (unset).

Use tierstream cold-load pipeline.

- **Preconditions:** Supported tierstream loader and model storage.
- **Automatic selection:** Pipeline unless serial environment override.
- **Fallback notice:** Loader errors propagate; no generic retry promise.
- **Exactness evidence:** Replica gate pass, complete target-greedy token vectors and canonical state/position digests equal within the standalone Q2/Q8 identity; pressure and forced-window gates cover committed-prefix state.
- **Off switch:** DG_LOAD_SERIAL=1
- **Measured gain:** Full loading 108.7 -> 61.8 s in the published workload
- **Implementation / evidence:** [Standalone defaults and gates](models/deepseek-v4.1/rtx-standalone.md#optimizations-default-on-and-off-switches)

<a id="rtx-warmup"></a>

### Graph warm-up

**Engine:** `deepseek-rtx`. **Control:** `--warmup-graphs`. **Default:** auto (0,8 in serve).

Capture common graphs before readiness.

- **Preconditions:** Persistent serve worker and supported graph sizes.
- **Automatic selection:** Serve warms 0,8; non-serve does not unless explicit.
- **Fallback notice:** Unsupported graph/config requests retain validation; no general refusal notice.
- **Exactness evidence:** Replica gate pass, complete target-greedy token vectors and canonical state/position digests equal within the standalone Q2/Q8 identity; pressure and forced-window gates cover committed-prefix state.
- **Off switch:** --warmup-graphs none
- **Measured gain:** First 16 steps 56.05 -> 33.99 ms/step
- **Implementation / evidence:** [Standalone defaults and gates](models/deepseek-v4.1/rtx-standalone.md#optimizations-default-on-and-off-switches)

<a id="rtx-residency"></a>

### Saved expert residency

**Engine:** `deepseek-rtx`. **Control:** `--residency-seed; --residency-save`. **Default:** auto.

Reuse valid placement and save on worker exit.

- **Preconditions:** Serve mode, compatible seed identity and writable destination for saves.
- **Automatic selection:** MODEL.gguf.residency unless STRIX_DS41_RESIDENCY overrides it; non-serve needs explicit save/warm-up requests.
- **Fallback notice:** Missing auto seed quietly uses route order; invalid auto seed gives one notice and falls back. Explicit seed errors are strict. Save uses temporary file + rename.
- **Exactness evidence:** Replica gate pass, complete target-greedy token vectors and canonical state/position digests equal within the standalone Q2/Q8 identity; pressure and forced-window gates cover committed-prefix state.
- **Off switch:** --residency-seed none; --residency-save none
- **Measured gain:** Step 0 332.6 -> 156.0 ms; first 16 steps -20%
- **Implementation / evidence:** [Standalone defaults and gates](models/deepseek-v4.1/rtx-standalone.md#optimizations-default-on-and-off-switches)

<a id="rtx-vocab"></a>

### Automatic draft vocabulary

**Engine:** `deepseek-rtx`. **Control:** `--draft-vocab`. **Default:** auto.

Select vocabulary directory for the drafter.

- **Preconditions:** STRIX_DS41_DRAFT_VOCAB directory or ds41-draft-vocab beside drafter.
- **Automatic selection:** auto:DIR if a directory is available; explicit flag wins.
- **Fallback notice:** Absent directory uses full vocabulary with one line.
- **Exactness evidence:** Replica gate pass, complete target-greedy token vectors and canonical state/position digests equal within the standalone Q2/Q8 identity; pressure and forced-window gates cover committed-prefix state.
- **Off switch:** --draft-vocab full
- **Measured gain:** No isolated measurement
- **Implementation / evidence:** [Standalone defaults and gates](models/deepseek-v4.1/rtx-standalone.md#optimizations-default-on-and-off-switches)

<a id="rtx-evict-auto"></a>

### Automatic scored eviction

**Engine:** `deepseek-rtx`. **Control:** `--evict lru|scored|auto`. **Default:** auto.

After a DSpark verify window, evict experts by the tierstream's learned score; after one-row plain steps keep the LRU walk.

- **Preconditions:** Standalone RTX replica with a tierstream that provides the auto policy (SS_DG_AUTO_EVICT); an older tierstream keeps lru with a notice.
- **Automatic selection:** auto when the linked tierstream has the policy; explicit `--evict` wins; `--baseline` = lru.
- **Fallback notice:** Older tierstream: one notice, lru.
- **Exactness evidence:** Only residency changes: chat token vectors identical across all 8 arms (lru/auto, forced-window and pressure gates).
- **Off switch:** --evict lru
- **Measured gain:** DSpark misses/token 10.55 -> 9.08 (-14 %), median +6.4 % tok/s (7 chats); plain decode neutral
- **Implementation / evidence:** [Standalone defaults and gates](models/deepseek-v4.1/rtx-standalone.md#optimizations-default-on-and-off-switches)

<a id="rtx-wb-stream"></a>

### Write-back stream

**Engine:** `deepseek-rtx`. **Control:** `--wb-stream` / `--no-wb-stream`, `STRIX_DS41_WB_STREAM=0|1`. **Default:** ON.

Deferred expert write-backs go out on tierstream's dedicated D2H stream (`dg_wb_stream`) instead of the demand stream, so they overlap the next layer's demand H2D copies. Same copies, same order, same destinations.

- **Preconditions:** Standalone RTX replica with a tierstream that has `dg_wb_stream`; load-time option.
- **Exactness evidence:** Transport only: chat token vectors identical across 4 alternating loads (off/on/on/off).
- **Off switch:** `--no-wb-stream` (or `STRIX_DS41_WB_STREAM=0`; `--baseline` turns it off)
- **Measured gain:** DSpark per commit: plain 14.37 to 14.07 ms (-2.0 %), controller 12.24 to 11.45 ms (-6.4 %); copy bench duplex 43.3 to 44.8 GB/s.
- **Implementation / evidence:** [Standalone defaults and gates](models/deepseek-v4.1/rtx-standalone.md#optimizations-default-on-and-off-switches)

<a id="rtx-ce-pacing"></a>

### Copy-engine write-back pacing

**Engine:** `deepseek-rtx`. **Control:** `--ce-pacing` / `--no-ce-pacing`, `STRIX_DS41_CE_PACING=0|1`. **Default:** ON.

Bound the background write-back bytes queued on the single WDDM copy engine to about one expert, so a demand fetch for the next layer never waits behind a long write-back queue. Demand and speculative fetches keep priority; unissued victims can still be cancelled.

- **Preconditions:** Standalone RTX replica; load-time option (no per-request switch).
- **Exactness evidence:** Only copy timing changes: chat token vectors identical across 4 alternating loads (base/on/base/on) and the exact, forced-window and pressure gates.
- **Off switch:** --no-ce-pacing (or STRIX_DS41_CE_PACING=0; --baseline turns it off)
- **Measured gain:** Neutral to small: adjacent loads DSpark +2.7 %, plain -0.5 %, full request wall -1.1 %; bracketed comparison within noise.
- **Implementation / evidence:** [Standalone defaults and gates](models/deepseek-v4.1/rtx-standalone.md#optimizations-default-on-and-off-switches)

<a id="rtx-prefill-host-tier"></a>

### Prefill pinned host expert tier (opt-in)

**Engine:** `deepseek-rtx`. **Control:** `--host-gib-auto G; --overlay OVERLAY.gguf; --host-pin-order layer|deadline|early`. **Default:** off (file-only streaming).

Keep up to G GiB of prefill experts in pinned host memory when it is available, instead of streaming every layer from file.

- **Preconditions:** DeepSeek CUDA prefill service on the RTX PRO with free pinned host memory; mandatory allocations are made first, each layer gets one non-waiting admission, demoted layers stream from file with the same bits.
- **Automatic selection:** None yet: opt-in until coexistence with the other services on the same GPU is qualified.
- **Fallback notice:** Layers that do not get a pinned slot stream from file; `/health` reports host-tier accounting.
- **Exactness evidence:** Exact: prefill state sha256, logits FNV and next token identical to file-only streaming on every exercised path (implicit and explicit tier, export modes, pipeline, whole-layer provider, forced demotion).
- **Off switch:** omit `--host-gib-auto`
- **Measured gain:** TTFT 1K -24..-30 % (16.2 -> 12.4 s interleaved), 8K -28 %, 30K -12 %
- **Implementation / evidence:** [host tier](models/deepseek-v4.1/rtx-prefill-host-tier.md)

### Lean decode state

**Engine:** `deepseek-rtx`. **Control:** `--lean-state`. **Default:** ON.

Keep only the decode-time attention state: an allocation ledger and a split at the maximum decode position replace the full prefill-sized buffers, so the freed VRAM holds more experts.

- **Preconditions:** Standalone RTX replica or CUDA decode tool.
- **Automatic selection:** Always on unless switched off; `--baseline` turns it off.
- **Fallback notice:** None; the state layout is fixed at load.
- **Exactness evidence:** Bitwise against the full state at 2K, 8K, 32K and 128K: prefill states and stream hashes, 64-step greedy logits and tokens, DSpark commit windows, replica gates, chat tokens and persistent-worker requests.
- **Off switch:** --no-lean-state
- **Measured gain:** 8K state 673 to 25 MiB; 32K 2,486 to 59 MiB (+264 expert slots, plain decode +3.0 %); 128K loads with a 195 MiB state (without it the replica does not fit in host memory).
- **Implementation / evidence:** [Standalone defaults and gates](models/deepseek-v4.1/rtx-standalone.md#optimizations-default-on-and-off-switches)

## MiniMax

```sh
strix-minimax-rank MODEL_DIR R usb4-auto OUTPUT_DIR
```

Launch both ranks with the deployment's transport/assets and requested workload, or use
`strix-minimax-serve MODEL_DIR --rank R --transport usb4-auto`. Inspect either command with
`--print-effective-config` before model/GPU work. The plain resolver supplies 8 slots, capacity 8256 and
max rows 4096 unless explicitly overridden. `STRIX_MM_BASELINE=1` puts all 27 resolver items below at their off values;
an explicit per-item environment value wins. It does not undo older built-in attention/index/MoE routes.
The resolver applies once before cached readers. Build-time scalar gu4 addressing is also on by default;
`STRIX_MINIMAX_GU4_SCALAR=OFF` selects its previous reader at build time.

The default exchange routes are controlled separately by `STRIX_MM_XFER`, `STRIX_MM_PFX` and
`STRIX_MM_PF_INTERLEAVE`; the resolver prints their effective selection. Preserve topology and memory budget
when comparing items. Built-in `--gate`/`--gold`, `--decode-check`, `--verify-trace` and `--xb-check` compare
golden logits, sequential/verify rows and exchange state. Speculative sessions require identical committed
token IDs to plain sessions. Use transport corruption checks as well as model gates for CRC changes.

<a id="mm-moe-wide"></a>

### Wide expert decode

**Engine:** `minimax`. **Control:** `STRIX_MMX_MOE_WIDE`. **Default:** 2.

Use wider expert kernels for N2-4.

- **Preconditions:** Supported MoE widths, quantization and N2-4 rows.
- **Automatic selection:** Resolver supplies 2 only when unset; explicit values win. Shape/core dispatch determines actual use.
- **Fallback notice:** Unsupported operator geometry keeps its supported dispatch without a universal decline notice; invalid explicit settings fail validation.
- **Exactness evidence:** Published same-identity qualification: Measurement: rows == alone, wide expert kernels at N2-4, N2 -3.0..-3.5 %, N4 -4..-6 %; repeat golden-logit/token/state and relevant exchange gates for the chosen workload.
- **Off switch:** STRIX_MMX_MOE_WIDE=0
- **Measured gain:** rows == alone, wide expert kernels at N2-4, N2 -3.0..-3.5 %, N4 -4..-6 %
- **Implementation / evidence:** [38-item resolver](../src/minimax/engine/mm_defaults.cpp), [rank gates](../apps/minimax_rank_main.cpp)

<a id="mm-index-conc"></a>

### Concurrent indexer

**Engine:** `minimax`. **Control:** `STRIX_MM_INDEX_CONC`. **Default:** 1.

Overlap independent index work.

- **Preconditions:** Decode indexer with valid stream/buffer ownership.
- **Automatic selection:** Resolver supplies 1 only when unset; explicit values win. Shape/core dispatch determines actual use.
- **Fallback notice:** Unsupported operator geometry keeps its supported dispatch without a universal decline notice; invalid explicit settings fail validation.
- **Exactness evidence:** Published same-identity qualification: Measurement: ids identical, 17/18 in-process block pairs faster, ~-0.2 ms/token; repeat golden-logit/token/state and relevant exchange gates for the chosen workload.
- **Off switch:** STRIX_MM_INDEX_CONC=0
- **Measured gain:** ids identical, 17/18 in-process block pairs faster, ~-0.2 ms/token
- **Implementation / evidence:** [38-item resolver](../src/minimax/engine/mm_defaults.cpp), [rank gates](../apps/minimax_rank_main.cpp)

<a id="mm-xfer-crc-deferred"></a>

### Deferred exchange CRC

**Engine:** `minimax`. **Control:** `STRIX_MMX_CRC`. **Default:** deferred.

Check transport CRC through deferred exchange completion.

- **Preconditions:** Both ranks on compatible deferred protocol; corruption checks remain enabled.
- **Automatic selection:** Resolver supplies deferred only when unset; explicit values win. Shape/core dispatch determines actual use.
- **Fallback notice:** Protocol errors/corruption still fail; the off value 1 means inline CRC, not disabled CRC.
- **Exactness evidence:** Published same-identity qualification: Measurement: tokens identical in 7 processes, each deferred arm below its inline neighbours by 0.04-0.12 ms/token; repeat golden-logit/token/state and relevant exchange gates for the chosen workload.
- **Off switch:** STRIX_MMX_CRC=1
- **Measured gain:** tokens identical in 7 processes, each deferred arm below its inline neighbours by 0.04-0.12 ms/token
- **Implementation / evidence:** [38-item resolver](../src/minimax/engine/mm_defaults.cpp), [rank gates](../apps/minimax_rank_main.cpp)

<a id="mm-xb-wait"></a>

### Exchange boundary wait

**Engine:** `minimax`. **Control:** `STRIX_MM_XB_WAIT`. **Default:** 1.

Use fused boundary wait scheduling.

- **Preconditions:** Compatible decode Xfer exchange boundary.
- **Automatic selection:** Resolver supplies 1 only when unset; explicit values win. Shape/core dispatch determines actual use.
- **Fallback notice:** Unsupported operator geometry keeps its supported dispatch without a universal decline notice; invalid explicit settings fail validation.
- **Exactness evidence:** Published same-identity qualification: Exchange boundary measurement: exact, 1K 48.56 -> 44.40 ms/token; repeat golden-logit/token/state and relevant exchange gates for the chosen workload.
- **Off switch:** STRIX_MM_XB_WAIT=0
- **Measured gain:** Exchange boundary measurement: exact, 1K 48.56 -> 44.40 ms/token
- **Implementation / evidence:** [38-item resolver](../src/minimax/engine/mm_defaults.cpp), [rank gates](../apps/minimax_rank_main.cpp)

<a id="mm-xb-inplace"></a>

### In-place exchange boundary

**Engine:** `minimax`. **Control:** `STRIX_MM_XB_INPLACE`. **Default:** 1.

Consume exchange results in place.

- **Preconditions:** Compatible decode Xfer buffers and ownership.
- **Automatic selection:** Resolver supplies 1 only when unset; explicit values win. Shape/core dispatch determines actual use.
- **Fallback notice:** Unsupported operator geometry keeps its supported dispatch without a universal decline notice; invalid explicit settings fail validation.
- **Exactness evidence:** Published same-identity qualification: Exchange boundary measurement: exact, 1K 48.56 -> 44.40 ms/token; repeat golden-logit/token/state and relevant exchange gates for the chosen workload.
- **Off switch:** STRIX_MM_XB_INPLACE=0
- **Measured gain:** Exchange boundary measurement: exact, 1K 48.56 -> 44.40 ms/token
- **Implementation / evidence:** [38-item resolver](../src/minimax/engine/mm_defaults.cpp), [rank gates](../apps/minimax_rank_main.cpp)

<a id="mm-xb-publish"></a>

### Producer exchange publish

**Engine:** `minimax`. **Control:** `STRIX_MM_XB_PUBLISH`. **Default:** 1.

Publish the exchange message from the producer.

- **Preconditions:** In-place boundary plus v4 linear core and decode MoE overlap form.
- **Automatic selection:** Resolver supplies 1 only when unset; explicit values win. Shape/core dispatch determines actual use.
- **Fallback notice:** Defaulted publish logs that the v4 linear/overlap core is required and switches off; explicit =1 fails when unavailable.
- **Exactness evidence:** Published same-identity qualification: Exchange boundary measurement: exact, 1K 48.56 -> 44.40 ms/token (falls back without the v4/overlap cores); repeat golden-logit/token/state and relevant exchange gates for the chosen workload.
- **Off switch:** STRIX_MM_XB_PUBLISH=0
- **Measured gain:** Exchange boundary measurement: exact, 1K 48.56 -> 44.40 ms/token (falls back without the v4/overlap cores)
- **Implementation / evidence:** [38-item resolver](../src/minimax/engine/mm_defaults.cpp), [rank gates](../apps/minimax_rank_main.cpp)

<a id="mm-xb-postilp"></a>

### Boundary post ILP

**Engine:** `minimax`. **Control:** `STRIX_MM_XB_POSTILP`. **Default:** 2.

Use LDS-staged mode-2 post-exchange partials.

- **Preconditions:** Supported decode boundary shapes/LDS capacity.
- **Automatic selection:** Resolver supplies 2 only when unset; explicit values win. Shape/core dispatch determines actual use.
- **Fallback notice:** Unsupported operator geometry keeps its supported dispatch without a universal decline notice; invalid explicit settings fail validation.
- **Exactness evidence:** Published same-identity qualification: Exchange boundary measurement: exact, 1K 48.56 -> 44.40 ms/token; repeat golden-logit/token/state and relevant exchange gates for the chosen workload.
- **Off switch:** STRIX_MM_XB_POSTILP=0
- **Measured gain:** Exchange boundary measurement: exact, 1K 48.56 -> 44.40 ms/token
- **Implementation / evidence:** [38-item resolver](../src/minimax/engine/mm_defaults.cpp), [rank gates](../apps/minimax_rank_main.cpp)

<a id="mm-xb-warm"></a>

### Boundary warm reads

**Engine:** `minimax`. **Control:** `STRIX_MM_XB_WARM`. **Default:** 8.

Warm 8 MiB of boundary data.

- **Preconditions:** Decode exchange boundary and supported memory region.
- **Automatic selection:** Resolver supplies 8 only when unset; explicit values win. Shape/core dispatch determines actual use.
- **Fallback notice:** Unsupported operator geometry keeps its supported dispatch without a universal decline notice; invalid explicit settings fail validation.
- **Exactness evidence:** Published same-identity qualification: Exchange boundary measurement: exact, 1K 48.56 -> 44.40 ms/token; repeat golden-logit/token/state and relevant exchange gates for the chosen workload.
- **Off switch:** STRIX_MM_XB_WARM=0
- **Measured gain:** Exchange boundary measurement: exact, 1K 48.56 -> 44.40 ms/token
- **Implementation / evidence:** [38-item resolver](../src/minimax/engine/mm_defaults.cpp), [rank gates](../apps/minimax_rank_main.cpp)

<a id="mm-xb-warm-o"></a>

### o_proj warm during decode attention

**Engine:** `minimax`. **Control:** `STRIX_MM_XB_WARM_O`. **Default:** 8.

The decode attention kernels of a layer leave memory nearly idle; a side stream reads the first 8 MiB of the layer's
o_proj weights into the memory-side cache meanwhile (gated on the end of the q/k/v and index projections).

- **Preconditions:** Decode exchange module path with the optimized linears (two-rank decode steps).
- **Automatic selection:** Resolver supplies 8 only when unset; explicit values win; 0 disables.
- **Exactness evidence:** Cache state only; decode logits bitwise on both ranks vs off at N1/N4/N8 and a 4-row verify window; in-process matched replay identical.
- **Off switch:** STRIX_MM_XB_WARM_O=0
- **Measured gain:** C1 8K two-node decode 44.64-44.66 -> 44.01-44.07 ms/token (-1.3 %); 14 MiB is slower.
- **Implementation / evidence:** [resolver](../src/minimax/engine/mm_defaults.cpp), [rank gates](../apps/minimax_rank_main.cpp) (`--ab xbwarmo`, `--xb-check` cfg `o`)

<a id="mm-moe-tight-grid"></a>

### Tight decode MoE grids

**Engine:** `minimax`. **Control:** `STRIX_MMX_MOE_TIGHT_GRID`. **Default:** 1.

The routed gate/up and down launches size their slot dimension to min(32, 4N) + 1 rows instead of 33; the dropped
rows returned before any work, so at N = 1 about 10,000 empty CTAs per launch are no longer dispatched.

- **Preconditions:** v4 decode MoE launches (N = 1..8).
- **Automatic selection:** Resolver supplies 1 only when unset; read per call.
- **Exactness evidence:** Decode logits bitwise on both ranks vs off at N1/N4/N8 and a 4-row verify window; in-process matched replay identical.
- **Off switch:** STRIX_MMX_MOE_TIGHT_GRID=0
- **Measured gain:** C1 8K two-node decode 45.12-45.18 -> 44.60-44.68 ms/token (-1.2 %).
- **Implementation / evidence:** [MoE launches](../src/minimax/moe/mmx_moe.hip), [rank gates](../apps/minimax_rank_main.cpp) (`--ab moegrid`, `--xb-check` cfg `g`)

<a id="mm-moe-pipe"></a>

### Decode MoE routed gate/up and down in one launch

**Engine:** `minimax`. **Control:** `STRIX_MMX_MOE_PIPE`. **Default:** 2 via the engine resolver; raw-library unset is 0.

After the router + shared-expert launch, the routed gate/up and down run as one launch. CTAs take arrival tickets, so
each waits only on lower tickets that are already running; a down CTA starts as soon as the three gate/up blocks of its
input split are finished (per-block ready word carrying the route's epoch) instead of after the whole gate/up launch.
Form 2 runs the shared expert's down first (its inputs come from the previous launch); 1 runs it last.

- **Preconditions:** v4 decode MoE overlap form, calls of 2-4 rows (DSpark verify windows, C2-C4 steps).
- **Automatic selection:** Resolver supplies 2 only when unset; read per call. It replaces the four-row down split. N1 keeps two launches (measured 0.1 ms/token faster); 5-8 rows keep them too (the merged 8-row kernel needs ~150 VGPRs vs 85 apart and loses 15-19 %).
- **Exactness evidence:** Decode logits bitwise on both ranks vs off at N1/N2/N4 and a 4-row verify window; in-process matched replay identical; MoE bench --test (incl. a seeded epoch wrap with stale ready words) and --diverse --test bitwise.
- **Off switch:** STRIX_MMX_MOE_PIPE=0
- **Measured gain:** Two-node decode, in-process blocks: N2 58.9-59.3 -> 57.3-57.7 ms/step (-2.7 %), N4 81.8-82.6 -> 80.6-80.8 ms/step (-1.6 %).
- **Implementation / evidence:** [MoE launches](../src/minimax/moe/mmx_moe.hip), [rank gates](../apps/minimax_rank_main.cpp) (`--ab moepipe`, `--xb-check` cfg `f`)

<a id="mm-serve-lookup"></a>

### Serve prompt lookup

**Engine:** `minimax`. **Control:** `STRIX_MM_LOOKUP` (startup), `/admin/sched {"lookup": bool}` (runtime). **Default:** on.

Rank 0 keeps a prompt-lookup index (`include/strix/spec/lookup/index.hpp`) per request over its prompt and committed tokens.
Each cycle's longest earlier match is scored against what the request then commits (per match length and depth). A
request drafts its window from the match where the expected tokens per second of the whole cycle beat its alternative
(its measured DSpark windows while DSpark may draft, else a plain row); DSpark plans the other requests in the rows left.

- **Exactness evidence:** draft source only, greedy verification decides every token; generated token IDs identical with lookup on and off in every measured arm.
- **Off switch:** STRIX_MM_LOOKUP=0; /admin/sched lookup false; STRIX_MM_BASELINE=1
- **Measured gain:** Two-node serve, one load, lookup switched per request batch: copy-heavy rewrite (C1, DSpark off) 23.65 / 23.44 -> 26.01 / 25.69 tok/s (+9.8 %); agent edit / agent JSON / prose at C1 and four concurrent requests equal within noise (DSpark keeps drafting where it is admitted; no lookup window at C4 on these prompts).
- **Counters:** `/admin/sched` counters lookup_windows, lookup_drafted, lookup_accepted, lookup_s.

<a id="mm-sessions"></a>

### Conversation sessions

**Engine:** `minimax`. **Control:** `--session-cache, STRIX_SESSION_CACHE`. **Default:** on (two-node serve route).

A request that names a `session` parks its state in host RAM right after the reply; the next turn of that session
resumes from it and prefills only the new tokens. The route table qualifies `serve/usb4-auto/fixed-width-one-session-v1`;
any other route declines by name and runs as with sessions off. RAM is bounded at min(8 GiB, 25 % of MemAvailable after
the model load), at most 8 parked sessions; a full cache evicts other entries to resume one, and a resume that cannot fit
alone is refused before anything is evicted. Unnamed requests are unchanged. The disk tier is opt-in
(`--session-disk on` / `STRIX_SESSION_DISK=1`).

- **Preconditions:** The qualified two-node route; the request carries a `session` id; no constrained output (refused with a 400 naming `session`). Named requests decode without the DSpark drafter by default (grouped prefill, same ids); STRIX_MM_SESSION_DRAFT=1 restores it.
- **Automatic selection:** On for named requests on the qualified route; other routes decline by name. Explicit values win.
- **Fallback notice:** A declined route or a refused resume runs as with sessions off.
- **Exactness evidence:** 20-phase two-node gate, all pass: restored == live == fresh token ids and state digests; off == baseline; unnamed requests with sessions on == off; automatic admission == off. 21 paired turns, sessions vs off: ids identical every turn.
- **Off switch:** --session-cache off; STRIX_SESSION_CACHE=0; --baseline / STRIX_BASELINE=1
- **Measured gain:** Two nodes, turn 2 of a 6,989-token conversation (6,989-token prompt): whole reply wall time 16.16 / 15.20 s -> 5.16 / 3.84 s (3-4x); the plain run prefills the prompt in 13.46 / 12.51 s (519 / 559 tok/s), the session run restores all 6,989 tokens and prefills none. Turn-2 text identical, turn 1 unchanged; 21 paired turns: no resolved slowdown in any cell.
- **Implementation / evidence:** [session cache](minimax/session-cache.md), [serve](../apps/minimax_serve_main.cpp), [session store](../src/minimax/session/session_cache.cpp)

<a id="mm-serve-prefix"></a>

### Prefix reuse for unnamed requests (draft, opt-in)

**Engine:** `minimax` (`strix-minimax-serve`). **Control:** `STRIX_MM_SERVE_PREFIX`. **Default:** on for the cohort route (only `0` turns it off, `serve_runtime.cpp` `cohort_prefix_requested`); off on the one-slot private lead (exactly `1` turns it on). This section describes the private lead.

A request without a `session` id whose prompt shares at least one whole prefill group of leading
tokens with the tokens still resident in a free slot starts in that slot and prefills only the rest: the lead keeps
each slot's resident token ids, picks the free slot with the longest match, rounds it down to whole chunks, and the
prefill command carries the first position (`pstart`) to the follower. Reuse preserves prefill boundaries: a
prefill tiles its rows from the chunk's first row, so a suffix opening inside a chunk does not reproduce the bits of a
full prefill. Alignment is conservatively `--max-rows` times 2 chunks (default 4096 x 2 = 8192 tokens; narrower than
the default prefill group of 4 chunks, which changes the schedule but not the chunk bits), including when grouping is
disabled. Only completed prefill rows are reusable; generated rows never extend the record.
The KV rows are the slot's own cache, so the reuse lasts until
another request takes the slot. Reused tokens are reported as `cached_tokens`, in `strix_prompt_tokens_cached_total`
and as `capabilities.prefix_cache` in `/api/status`.

- **Preconditions:** `STRIX_MM_SERVE_PREFIX=1` on both ranks (each rank votes in the hello; one missing vote keeps every prefill whole and the wire bytes unchanged). Baseline disables the vote. Not for a nested prompt or a request admitted as a DSpark context (both prefill in full). Both ranks must use the same chunk/group configuration. A session command clears every slot's resident record. Cancellation retains only a previously reused prefix.
- **Automatic selection:** None; explicit opt-in only.
- **Fallback notice:** Rank 0 prints `prefix reuse off` when it asked and the peer did not vote.
- **Exactness gates:** CPU: `strix-minimax-lead-tests` covers aligned boundaries, cancellation, decode-row exclusion, `pstart` / suffix on the wire, default OFF, hello votes and session invalidation. Two-node: `tests/minimax_prefix_cache_gpu_gate.py` compares greedy token IDs of matched prompts with reuse on and off and requires reuse to fire; pass `--alignment` matching the configured group alignment. It has no logit or state digest. Device validation of complete token IDs, logits and canonical state remains pending; token equality alone does not qualify full exactness. This feature remains draft and opt-in.
- **Off switch:** unset `STRIX_MM_SERVE_PREFIX` (or any value other than `1`) and restart both ranks.
- **Measured gain:** None claimed. The skipped work is the prefill of the shared prefix.
- **Implementation / evidence:** [lead](../src/minimax/serve/minimax_lead.hpp), [control](../src/minimax/serve/minimax_control.hpp), [gate](../tests/minimax_prefix_cache_gpu_gate.py)

<a id="mm-serve-dspark"></a>

### DSpark automatic admission

**Engine:** `minimax`. **Control:** `STRIX_MM_SERVE_DSPARK`; `--dspark-mode`. **Default:** auto.

The frozen prior `structural-v1` promotes eligible C1 JSON/code markers and prompts
of at least 6551 tokens into the legacy automatic controller. Other prose stays plain without
neural probes. The server's default prior is `probe-v1`: the same structural cells, and prose also
gets a context on a route whose rounds are chosen from observed acceptance (the shared lane
speculation regime, the default where the pair can draft); elsewhere it equals `structural-v1`.
With one slot, prompts above one prefill chunk default to interleaved prefill without a drafter
context. `STRIX_MM_SERVE_DSPARK_LONG=1` allows chunk-serial tap streaming, the multi-slot
default outside baseline mode. `0` sets the one-chunk limit. `STRIX_MM_DSPARK_PRIOR=structural-v1`
restores the frozen prior. `STRIX_MM_DSPARK_PRIOR=unqualified-v1` or `--dspark-prior unqualified-v1`
restores conservative plain admission. Thresholds and route reasons are documented in the
qualification contract. Serve node qualification under the pre-registered not-slower rule
(same load, mode switched per request): JSON -34.6 %, code -17.5 % wall time, Spanish prose and
English story plain and not slower, identical generated tokens in every class; long prompts on
serve used the earlier one-chunk limit in that measurement; the new defaults have no native timing claim.

- **Preconditions:** Local compatible assets, room for the block, context capacity and the admitted lane schedule. Context-bearing prompts stream taps chunk-serial; grouped trailing taps remain unqualified. The legacy cohort schedule keeps its one-context auto limit; the shared regime prices rounds within its live-width limit.
- **Compatibility:** `1|on` selects the legacy serve controller; rank `auto:legacy`, `auto:nogate` and `fixed:K` remain explicit. Serve still uses full Markov; candidate resolver items apply to rank neural policies.
- **Off switch:** `STRIX_MM_SERVE_DSPARK=0`, `--dspark-mode off`, `/admin/sched` `dspark:false` or `dspark_mode:"off"`. Baseline supplies 0 unless overridden. `STRIX_MM_SERVE_DSPARK_INFLIGHT=0` prevents legacy context admission; the cap otherwise defaults to 8 (`=1` restores one context; on the legacy cohort schedule auto still keeps one).
- **Qualification:** [Contracts and paired protocol](engine/serving/dspark-auto-qualification.md). A paired 95% interval wholly slower rejects a selected regime; a straddling interval is not proof of equivalence. No minimum percentage gain veto.
- **Implementation:** [Resolver](../src/minimax/engine/mm_defaults.cpp), [host admission](../src/minimax/dspark/minimax_auto.hpp), [CPU tests](../tests/minimax_auto_tests.cpp).

<a id="mm-dspark-attn"></a>

### DSpark attention

**Engine:** `minimax`. **Control:** `STRIX_MM_DSPARK_ATTN`. **Default:** 2.

Use mode-2 drafter attention.

- **Preconditions:** Attached compatible DSpark drafter and attention geometry.
- **Automatic selection:** Resolver supplies 2 only when unset; explicit values win. Shape/core dispatch determines actual use.
- **Fallback notice:** Unsupported operator geometry keeps its supported dispatch without a universal decline notice; invalid explicit settings fail validation.
- **Exactness evidence:** Plain fallback uses the unchanged target schedule; promoted structural-v1 cells use legacy greedy verification; serve A/B: generated token IDs (ids_fnv) and text identical with auto and off for JSON, code, Spanish prose and English story.
- **Off switch:** STRIX_MM_DSPARK_ATTN=0
- **Measured gain:** Drafter measurement: bitwise, drafter attention B/A 0.964-0.975 / 0.918-0.924 / 0.815-0.819 at ctx 300/1000/4095
- **Implementation / evidence:** [38-item resolver](../src/minimax/engine/mm_defaults.cpp), [rank gates](../apps/minimax_rank_main.cpp)

<a id="mm-draft-lin"></a>

### Grouped draft linears

**Engine:** `minimax`. **Control:** `STRIX_MM_DRAFT_LIN`. **Default:** opt.

Group q/k/v and gate/up draft projections.

- **Preconditions:** Attached EXL3 draft linears with supported shapes.
- **Automatic selection:** Resolver supplies opt only when unset; explicit values win. Shape/core dispatch determines actual use.
- **Fallback notice:** Unsupported operator geometry keeps its supported dispatch without a universal decline notice; invalid explicit settings fail validation.
- **Exactness evidence:** Published same-identity qualification: Optimized draft linears (measurement evidence); repeat golden-logit/token/state and relevant exchange gates for the chosen workload.
- **Off switch:** STRIX_MM_DRAFT_LIN=lib
- **Measured gain:** Optimized draft linears (measurement evidence)
- **Implementation / evidence:** [38-item resolver](../src/minimax/engine/mm_defaults.cpp), [rank gates](../apps/minimax_rank_main.cpp)

<a id="mm-linear-v11"></a>

### Draft-block linear core v11

**Engine:** `minimax`. **Control:** `STRIX_MMX_LINEAR_V11`. **Default:** 1.

A linear core scheduled for the 7-row DSpark draft block (q+k+v, o and gate+up groups).

- **Preconditions:** DSpark draft block at 7 rows through the scheduled linear path; other callers keep their forms.
- **Automatic selection:** Resolver supplies 1 only when unset; explicit values win.
- **Fallback notice:** Shapes outside the schedule keep the previous core.
- **Exactness evidence:** Same output bits as v10 (bitwise over every scheduled form and layer); speculative ids == greedy 36/36.
- **Off switch:** STRIX_MMX_LINEAR_V11=0
- **Measured gain:** DSpark draft block -11.9 %
- **Implementation / evidence:** [38-item resolver](../src/minimax/engine/mm_defaults.cpp), [rank gates](../apps/minimax_rank_main.cpp)

<a id="mm-markov-cand"></a>

### DSpark Markov candidate form

**Engine:** `minimax`. **Control:** `STRIX_MM_MARKOV; STRIX_MM_MARKOV_C; STRIX_MM_MARKOV_H; STRIX_MM_MARKOV_TOPC`. **Default:** cand, C 4096, H 8192, top-C v2.

The drafter's Markov chain runs over a candidate set (exact top-C per row) with one device-to-device payload exchange
per draft instead of a full-vocabulary scan and host exchange per step.

- **Preconditions:** Attached DSpark drafter on the pair.
- **Automatic selection:** Resolver supplies the four values only when unset; explicit values win.
- **Fallback notice:** A draft whose candidate set cannot cover the chain falls back to the full chain for that draft.
- **Exactness evidence:** Target verify is unchanged, so committed tokens equal plain greedy (ids == greedy on every gated session); top-C v2 payloads == v1 == CPU, including ties, +/-0 and NaN.
- **Off switch:** STRIX_MM_MARKOV=full (C/H/TOPC: 1024/2048/v1)
- **Measured gain:** ~1.7 ms saved per draft; DSpark median tok/s +1.1 to +1.6 % across json/code/English/Spanish prompts, acceptance unchanged
- **Implementation / evidence:** [38-item resolver](../src/minimax/engine/mm_defaults.cpp), [rank gates](../apps/minimax_rank_main.cpp), [shared form resolver](../src/minimax/dspark/markov_form.hpp), [serve drafts](../src/minimax/serve/minimax_device_draft.hpp)
- **Serve:** the pair server binds the same form for paired-head drafts (startup rank agreement of form, C, |H|, exchange and check; `rank R: MiniMax dspark markov ... blocks= fallbacks= checks=` at shutdown). The measured gain above is the rank CLI's; serve native timing is pending.

<a id="mm-markov-device-gate"></a>

### DSpark Markov device gate

**Engine:** `minimax`. **Control:** `STRIX_MM_MARKOV_DEVICE_GATE`. **Default:** 1 (EXACT schedule; resolver item
`markov_device_gate`, `STRIX_MM_BASELINE=1` resolves 0).

With the candidate form and the device payload exchange, each drafted block waits on the host three times: after the
top-C selection, for the two count arrays, and for the picks. With `=1` the shared gated chain kernels
(`gated_cand_kernel` / `gated_pick_kernel`, [admission predicate](../include/strix/spec/dspark/markov_cand_gate.hpp))
test both payloads' counts on the device. The counts then return with the picks, so the block has one copy and one
wait.

- **Preconditions:** `STRIX_MM_MARKOV=cand` (or `ab` sessions running cand) and `STRIX_MM_MARKOV_XCHG=device`. With the
  host exchange the payload is already on the host, so the form stays `host` (reason `host-exchange`). The full chain
  reports `full-chain`.
- **Fallback notice:** A nonfinite base logit refuses the chain on both ranks at the same block (the gated kernels write
  nothing). Both ranks return false after the single wait and run the full chain, as the host form does. Shutdown line:
  `gate=device host-waits= refused=`.
- **Exactness evidence:** The admitted chain uses the same kernel bodies, payload and order as the host form, so it
  proposes the same drafts bit for bit. The target verifies every token. Host tests: the predicate equals the
  incumbent decision on all 3^14 count patterns at three values of C, plus a two-rank protocol model. ISA: all 9
  pre-existing candidate-chain kernels are identical. The two gated kernels have 0 scratch and 0 spills.
- **Off switch:** `STRIX_MM_MARKOV_DEVICE_GATE=0` restores the host form. Any value other than 0 or 1 is refused.
- **Measured gain:** pair decode +2 % together with the output-split drafter (EXACT, gfx1151 pair, same drafts).
- **Implementation:** [form resolver](../src/minimax/dspark/markov_form.hpp), [CandMarkov::draft_gated](../src/minimax/dspark/markov_cand.hip).

<a id="mm-dspark-tp2"></a>

### DSpark output-split drafter (TP2)

**Engine:** `minimax`. **Control:** `STRIX_MM_DSPARK_TP2` (`0`/`none`, `mlp`, `1`/`all`). **Default:** `all` (EXACT
schedule; resolver item `dspark_tp2`, `STRIX_MM_BASELINE=1` resolves `none`).

The 5-layer MXFP8 drafter body (1.72 GB) is replicated, so each rank reads all of it for every drafted block. With the
split, rank r stores and reads only its half of the output rows of the split linears. One device exchange of the two
`[rows][n]` halves, followed by two strided copies, rebuilds the full activation on both ranks
([plan](../include/strix/spec/dspark/output_split.hpp)).

| Set | Split kinds | Exchanges per layer | Weights read per rank and draft | Saved per rank |
|---|---|---|---|---|
| none | — | 0 | 1.72 GB | — |
| mlp | gate, up, down | 2 (252 KiB sent at 7 rows) | 1.14 GB | 0.58 GB (−2.7 ms at 215 GB/s, floor) |
| all | q, o, gate, up, down | 4 (448 KiB sent at 7 rows) | 0.88 GB | 0.84 GB (−3.9 ms at 215 GB/s, floor) |

The saving also applies to device memory, per node.

- **Preconditions:** Two ranks, the drafter's built-in MXFP8 linears (no `--dspark-exl3`; its hook carries whole
  matrices), and block passes in lockstep (no `STRIX_MM_SERVE_SLOT_DRAFT` slot-owner drafts). `STRIX_MM_BASELINE=1`
  resolves off. Both ranks agree the placement with one `peer2` before the upload. A mismatch aborts both ranks.
- **Exactness evidence:** Every output element is still one rank's complete dot product of its own weight row, in the
  kernel's own order. The gathered activations equal the replicated ones bit for bit, so the drafts are unchanged and
  the target verifies every token. Host test: a replica of the kernels' lane order (chunk-16, xor butterfly), split vs
  replicated, bitwise at 1, 7 and 32 rows on both ranks, with a negative control. ISA: all 89 drafter kernels are
  identical, with no new kernel and no new device buffer (the halves use the pass's existing activation buffers).
- **Cost:** 20 (all) or 10 (mlp) device exchanges per drafted block, plus 2 strided copies each. Whether they cost
  less than the bytes they save depends on the link's small-message latency.
- **Measured gain:** `all` on the gfx1151 pair: 840 MB less device memory per node and, with the Markov device gate,
  pair decode +2 % (EXACT, same drafts). A configuration that does not meet the preconditions resolves `none` and
  prints its reason (`world`, `linear-hook`, `rank-local-drafts`, `baseline`).
- **Off switch:** `STRIX_MM_DSPARK_TP2=0` restores the replicated drafter. Any value other than those listed is refused.
- **Implementation:** [drafter](../src/minimax/dspark/hip_minimax_dspark.hip) (`gather_halves`, `split_linear`), serve
  startup ([serve_runtime.cpp](../src/minimax/serve/serve_runtime.cpp)), rank CLI spec sessions.

<a id="mm-pf-core-v4"></a>

### v4 MoE prefill core

The v4 core path is the only MiniMax MoE prefill path.

<a id="mm-pf-msa-batch"></a>

### MSA prefill batching

**Engine:** `minimax`. **Control:** `STRIX_MM_PF_MSA_BATCH`. **Default:** 1.

Batch compatible MSA work across prompt rows.

- **Preconditions:** Prefill rows with supported MSA geometry.
- **Automatic selection:** Resolver supplies 1 only when unset; explicit values win. Shape/core dispatch determines actual use.
- **Fallback notice:** Unsupported operator geometry keeps its supported dispatch without a universal decline notice; invalid explicit settings fail validation.
- **Exactness evidence:** Published same-identity qualification: Prefill measurement: exact, combined prefill TTFT 1K -17 %, 8K -20 %; repeat golden-logit/token/state and relevant exchange gates for the chosen workload.
- **Off switch:** STRIX_MM_PF_MSA_BATCH=0
- **Measured gain:** Prefill measurement: exact, combined prefill TTFT 1K -17 %, 8K -20 %
- **Implementation / evidence:** [38-item resolver](../src/minimax/engine/mm_defaults.cpp), [rank gates](../apps/minimax_rank_main.cpp)

<a id="mm-pf-attend4"></a>

### Four-way prefill attend

**Engine:** `minimax`. **Control:** `STRIX_MM_PF_ATTEND4`. **Default:** 1.

Use the admitted four-way attend schedule.

- **Preconditions:** Supported prefill attention groups and row layout.
- **Automatic selection:** Resolver supplies 1 only when unset; explicit values win. Shape/core dispatch determines actual use.
- **Fallback notice:** Unsupported operator geometry keeps its supported dispatch without a universal decline notice; invalid explicit settings fail validation.
- **Exactness evidence:** Published same-identity qualification: Prefill measurement: exact, combined prefill TTFT 1K -17 %, 8K -20 %; repeat golden-logit/token/state and relevant exchange gates for the chosen workload.
- **Off switch:** STRIX_MM_PF_ATTEND4=0
- **Measured gain:** Prefill measurement: exact, combined prefill TTFT 1K -17 %, 8K -20 %
- **Implementation / evidence:** [38-item resolver](../src/minimax/engine/mm_defaults.cpp), [rank gates](../apps/minimax_rank_main.cpp)

<a id="mm-pf-router-batch"></a>

### Batched prefill router

**Engine:** `minimax`. **Control:** `STRIX_MM_PF_ROUTER_BATCH`. **Default:** 1.

Compute compatible router rows together.

- **Preconditions:** Supported router row blocks.
- **Automatic selection:** Resolver supplies 1 only when unset; explicit values win. Shape/core dispatch determines actual use.
- **Fallback notice:** Unsupported operator geometry keeps its supported dispatch without a universal decline notice; invalid explicit settings fail validation.
- **Exactness evidence:** Published same-identity qualification: Prefill measurement: exact, combined prefill TTFT 1K -17 %, 8K -20 %; repeat golden-logit/token/state and relevant exchange gates for the chosen workload.
- **Off switch:** STRIX_MM_PF_ROUTER_BATCH=0
- **Measured gain:** Prefill measurement: exact, combined prefill TTFT 1K -17 %, 8K -20 %
- **Implementation / evidence:** [38-item resolver](../src/minimax/engine/mm_defaults.cpp), [rank gates](../apps/minimax_rank_main.cpp)

<a id="mm-pf-mtfit"></a>

### MoE tile fit

**Engine:** `minimax`. **Control:** `STRIX_MMX_PREFILL_MTFIT`. **Default:** 1.

Choose fitting prefill MoE tiles.

- **Preconditions:** Supported prefill core and expert row geometry.
- **Automatic selection:** Resolver supplies 1 only when unset; explicit values win. Shape/core dispatch determines actual use.
- **Fallback notice:** Unsupported operator geometry keeps its supported dispatch without a universal decline notice; invalid explicit settings fail validation.
- **Exactness evidence:** Published same-identity qualification: Prefill measurement: exact, combined prefill TTFT 1K -17 %, 8K -20 %; repeat golden-logit/token/state and relevant exchange gates for the chosen workload.
- **Off switch:** STRIX_MMX_PREFILL_MTFIT=0
- **Measured gain:** Prefill measurement: exact, combined prefill TTFT 1K -17 %, 8K -20 %
- **Implementation / evidence:** [38-item resolver](../src/minimax/engine/mm_defaults.cpp), [rank gates](../apps/minimax_rank_main.cpp)

<a id="mm-pf-msa-rework"></a>

### MSA prefill mode 5

**Engine:** `minimax`. **Control:** `STRIX_MM_PF_MSA_REWORK`. **Default:** 6 (mode 5 below is the previous default).

Rework attention scheduling without changing the reference result.

- **Preconditions:** Supported MSA prefill shapes and row buffers.
- **Automatic selection:** Resolver supplies 5 only when unset; explicit values win. Shape/core dispatch determines actual use.
- **Fallback notice:** Unsupported operator geometry keeps its supported dispatch without a universal decline notice; invalid explicit settings fail validation.
- **Exactness evidence:** Mode 5 vs 3: prefill tokens, attention state fnv and final-row fnv identical across all arms on both ranks; kernel tests bitwise for every rework mode. Mode 3: published same-identity qualification (8K B/A 0.963 / 0.957 / 0.972).
- **Off switch:** STRIX_MM_PF_MSA_REWORK=3 (previous default), =0 (original)
- **Measured gain:** Mode 5 (= mode 3 with packed two-head probability evaluation) vs mode 3, GPU, two Strix Halo nodes over 2x USB4 Gen3, PerfOpt kernel, one binary, rank --ab pfmsarework (A=3, B=5; A B A B A B A prefills) in two processes: 8K TTFT B - bracketing A mean -0.129 s, 1K -0.109 s (n=6 each, intervals include 0, not slower); producers -2.9 %, attention -1 % in the kernel bench. Mode 3 vs the original: 8K B/A 0.963 / 0.957 / 0.972
- **Implementation / evidence:** [38-item resolver](../src/minimax/engine/mm_defaults.cpp), [rank gates](../apps/minimax_rank_main.cpp)

<a id="mm-pf-tail-stream"></a>

### Prefill MoE tail classes beside the MT8 launch

**Engine:** `minimax`. **Control:** `STRIX_MMX_PREFILL_TAIL_STREAM`. **Default:** 1.

Run the small row-tile classes (MT 1-7, each with its own launch and register budget) on a side stream while the 128-row MT8 launch runs, and join them before the stage's consumer (gate/up finish, down combine).

- **Preconditions:** v4 prefill MoE core with the MT-fit row tiles (the defaults); a stage forks only when it has both MT8 and tail items.
- **Automatic selection:** Resolver supplies 1 only when unset; explicit values win.
- **Fallback notice:** None needed: =0 launches every class on the caller's stream, as before.
- **Exactness evidence:** Same items, kernels and split partials; each class writes its own experts' partials, and the stage consumer waits for both streams. Bench: partials, tile-major inputs and outputs byte-identical to one stream (PIPE 1 and 2, crafted row counts, synthetic 3/4/5/6/8-bit and real weights); prefill state, final rows and tokens identical on both ranks in every PAIR arm at 1K and 8K.
- **Off switch:** STRIX_MMX_PREFILL_TAIL_STREAM=0
- **Measured gain:** MoE call, real weights and routes of one layer, 5 interleaved runs: 4096 rows 49.31 -> 47.81 ms (-3.0 %), 2048 rows -1.9 %, 1024 rows -1.9 %. Two Strix Halo nodes over 2x USB4, in-process A B A B A B A: 1K TTFT -0.1 to -1.1 % (every B faster, two runs), 8K mean -1.6 % (5 of 6 arms faster, one +2.3 % within the 8K noise); 32K fresh process per arm (A B A, B A B): TTFT -0.8 % / -0.3 % against the bracketing arms, MoE GPU time 24.46 -> 24.21 s (mean of 3). Merging the tail classes into one launch instead is slower (+1.5 % at 4096 rows): the merged kernel takes the largest class's registers.
- **Implementation / evidence:** [kernel](../src/minimax/moe/mmx_prefill.hip), [resolver](../src/minimax/engine/mm_defaults.cpp), [bench tests](../tests/hip_mmx_moe_bench.hip)

<a id="mm-pf-pipe-tail"></a>

### Prefill MoE tail rows on the pipelined kernel

**Engine:** `minimax`. **Control:** `STRIX_MMX_PREFILL_PIPE_TAIL`. **Default:** 1.

The partial last block of an expert (row tiles MT 1-7) runs the pipelined grouped kernel (`item_pipe` with `FullRows = false`: the store is guarded, the loads stay unguarded inside the group's 16-row padding) instead of the scalar tail core. Shared policy `GroupedPrefillPolicy<.., PipeTail>::kPipeTail` (`src/moe_core/grouped_policy.hpp`).

- **Preconditions:** MT-fit row plans (`STRIX_MMX_PREFILL_MTFIT=1`, the default); other plans keep the old tail core. Class MT8 partial stays on the old kernel (that form spills).
- **Automatic selection:** Resolver supplies 1 only when unset; explicit values win; an even mask (bit = MT) selects classes for diagnosis.
- **Fallback notice:** None needed: =0 is the former tail core.
- **Exactness evidence:** Device fixture `strix-hip-mmx-moe-bench --pipe-tail-test` (launch-checked): 12,480 cells memcmp vs item_core_v3 with NaN-padded rows. Pair model: logits identical to the S1-off binary on 768 rows at 8K and 256 rows at 32K; state digests of both ranks equal to the reference.
- **Measured gain:** PAIR, one process per ticket, valid runs (no kfd eviction inside the TTFT window on either rank): 8K 12.68 -> 12.47 s, 32K 51.81 -> 50.91 s.
- **Off switch:** STRIX_MMX_PREFILL_PIPE_TAIL=0
- **Implementation / evidence:** [resolver](../src/minimax/engine/mm_defaults.cpp), [kernel](../src/moe_core/grouped_core.hpp)

<a id="mm-pf-pipe-pair"></a>

### Prefill MoE paired MT8 PIPE bands

**Engine:** `minimax`. **Control:** `STRIX_MMX_PREFILL_PIPE_PAIR`. **Default:** auto.

Two neighbouring CTAs of the 128-row MT8 PIPE launch split the 128 output columns into two 64-column halves: each wave decodes one weight tile instead of two, and the two halves share the decoded tiles through a double-buffered LDS stage (one LDS fence and barrier per k tile).

- **Preconditions:** v4 prefill MoE core with the PIPE MT8 kernel (the defaults); routed MoE calls only, dense prefill keeps the unpaired kernel.
- **Automatic selection:** auto pairs a MoE call when it has at least 2048 rows; 0 = never, 1 = every call. The resolver supplies auto only when unset; explicit values win.
- **Fallback notice:** None needed: smaller calls and =0 run the production PIPE kernel.
- **Exactness evidence:** Same operands, k order and split partials per output. Bench: split partials, tile-major gate/up and down inputs and outputs byte-identical to the unpaired kernel (PIPE 1 and 2, MT-fit off and on, synthetic and real weights, 36 cells); prefill state, final rows and tokens identical on both ranks in every PAIR arm at 1K, 8K and 32K.
- **Off switch:** STRIX_MMX_PREFILL_PIPE_PAIR=0
- **Measured gain:** MoE call, real weights and routes of one layer, 10 A B B A blocks, five runs: 4096 rows -0.9 to -1.5 % (e.g. 50.19 -> 49.43 ms; one noisy run -0.1 %), 2048 rows -0.6 to -1.0 %; 1024 rows mixed (-1.1 to +0.7 %), so it stays unpaired. Two Strix Halo nodes over 2x USB4, in-process A B A B A B A: 8K TTFT mean 14.14 -> 14.04 s (-0.7 %); 32K fresh process per arm (A B A, B A B): TTFT 63.70 -> 63.48 s (-0.3 %, within noise), MoE GPU time 22.86 -> 22.90 s (neutral).
- **Implementation / evidence:** [kernel](../src/minimax/moe/mmx_prefill_core.hpp), [dispatch](../src/minimax/moe/mmx_prefill.hip), [resolver](../src/minimax/engine/mm_defaults.cpp), [bench tests](../tests/hip_mmx_moe_bench.hip)

<a id="mm-pf-dense-band"></a>

### Prefill dense tall PIPE bands (opt-in)

**Engine:** `minimax`. **Control:** `STRIX_MMX_PREFILL_DENSE_BAND`. **Default:** 0 (off).

Dense prefill linears (attention q/k/v and o_proj) under PIPE can run tall bands instead of MT8 PIPE CTAs: one CTA
of 4 or 8 waves owns 32 output columns over 4 or 8 full 128-row tiles, decodes each weight tile once per band
(each wave decodes 16 / W states of the two tiles) and shares the decoded B fragments through a double-buffered
LDS stage, one barrier per k tile. Rows beyond the last full band keep the PIPE tiles and the tail.

- **Preconditions:** v4 prefill core with PIPE (the default); dense calls only. Values 0, 4 or 8.
- **Exactness evidence:** Same operands, WMMA chain and split partials per output as the PIPE kernel. Bench `test_prefill_dense`: band 0 / 4 / 8 byte-identical, T 1024, 1700 and 4096. TP2 8K and 32K state, token and result anchors equal, ranks agree.
- **Off switch:** `STRIX_MMX_PREFILL_DENSE_BAND=0` (default)
- **Measured gain:** None that clears noise, so it stays opt-in. Kernel bench at T4096 (band vs PIPE, interleaved): band 4 q -0.9 %, o -3.9 %, q+k+v -1.3 %, k+v +5.7 %; band 8 is slower (+2.3 to +13.6 %). TP2 32K TTFT, band 4 vs PIPE: -1.05 % (band first) and -0.57 % (PIPE first), mean -0.8 %, below the ±3 % single-run spread; band 8 +0.6 % (one pair). Default flip needs more pairs.
- **Implementation / evidence:** [kernel](../src/moe_core/grouped_core.hpp), [dispatch](../src/minimax/moe/mmx_prefill.hip), [bench tests](../tests/hip_mmx_moe_bench.hip)

<a id="mm-pf-lds-input"></a>

### Prefill MT8 PIPE input rows staged in LDS

**Engine:** `minimax`. **Control:** `STRIX_MMX_PF_LDS_INPUT`. **Default:** 1 (resolver item `pf_lds_input`;
`STRIX_MM_BASELINE=1` resolves 0, and the kernel library's own default without the resolver stays 0).

The four waves of an MT8 PIPE CTA cover different output columns of the same 128 rows, so without the stage each
wave loads the same eight A row tiles of every K step from global memory. With the switch on, the CTA loads them once:
each of the 128 threads loads one 32-byte row of the next K step and stores it into an 8 KiB LDS double buffer; the
waves read their fragments from LDS (bank 0 before the weight decode, bank 1 after bank 0's WMMAs). There is one
LDS-only barrier per K step, so global prefetches stay in flight across it. The two 16-byte halves of a row are kept in
two planes, so every LDS access of a wave touches consecutive 16-byte slots (no bank conflicts; lanes 16-31 read the
same slots as lanes 0-15). Applies to the unpaired CTAs of `dq_pipe_pair_kernel` and `dq_pipe_kernel` (device plan)
and to `dense_pipe_fused_kernel<8>`. The paired bands, N16, the PIPE_TAIL instantiations and the host-plan kernels keep
the global loads.

- **Preconditions:** v4 prefill core with PIPE (the default) and the device plan; values 0 or 1; restart both ranks.
- **Resources (gfx1151):** LDS 8 KiB per CTA (the pair kernel's exchange grows from 4 to 8 KiB and also holds the
  stage; the dense kernel reuses its 8 KiB drain). VGPRs with clang 23: pair kernel 233 (incumbent 239-247), unpaired
  kernel 224 (239-247), dense kernel 213-221 (239-247); no scratch and no spills, occupancy 6 (Packed dense: 7). The CI
  image's ROCm 7.2.4 compiler builds the staged dense kernel without scratch (212-229 VGPRs). There, the staged pair and
  unpaired kernels keep the incumbent's spill (48 B / 28 spills; 60 B / 30 spills against the incumbent's 56 B / 31). Their
  allowance lines carry these values. A staged kernel that needs scratch is declined at its first launch
  (`strix-decline/v1`, origin backend), and the incumbent kernel runs.
- **Exactness evidence:** Pure data movement: same fragments, WMMA chain and stores. Host test
  `strix-moe-pipe-input-stage-tests` checks that the copy covers every byte once and that fragments equal the global
  loads byte for byte. It also checks that the schedule never reads a buffer in the barrier phase that writes it, and
  that the LDS accesses are free of bank conflicts (a row-major negative control is caught). With the switch off, the
  kernels are ISA-identical per function to the incumbent build. Native device-bench arms: `test_prefill_device` `*.lds`
  and `test_prefill_dense` `lds` (both arms bitwise equal).
- **Off switch:** `STRIX_MMX_PF_LDS_INPUT=0` restores the global loads.
- **Measured gain:** EXACT, gfx1151 pair prefill of 2 x 32.5K tokens: -581 ms.
- **Implementation / evidence:** [stage map](../src/moe_core/pipe_input_stage.hpp), [kernel](../src/moe_core/grouped_core.hpp),
  [dispatch](../src/minimax/moe/mmx_prefill.hip), [host test](../tests/moe_pipe_input_stage_tests.cpp),
  [bench tests](../tests/hip_mmx_moe_bench.hip)

<a id="core-iu4-wscale-defer"></a>

### IU4 tiled core: weight scale converted at the LDS store

**Engine:** `minimax` (shared `src/core/tiled_core.hpp`; GLM INT4 uses the same core). **Control:** none. **Default:** on.

The grouped and dense IU4 tiled core converted the F16 weight scale to FP32 inside `fetch()`, right after it issued
the next stage's loads, so every wave waited for those loads (`s_waitcnt vmcnt`) before the stage's WMMA. The
scale now stays F16 in registers until `store()` writes it to LDS after the WMMA.

- **Preconditions:** IU4 tiled core plans (FAST_I4 MoE, the INT4 chain, GLM INT4).
- **Exactness evidence:** F16 to FP32 conversion is exact; same FP32 value at the same LDS slot. gfx1151 ISA: the wait is gone, VGPR -1, no spills, occupancy unchanged. Grouped microbench output bitwise across plans.
- **Off switch:** None (code motion only).
- **Measured gain:** Grouped IU4 microbench (MiniMax shapes, A B B A): plan 2 gate K6144 N1536 -6.8 % (T4096) / -5.9 % (T8192), down K1536 N6144 -4.9 % / -4.2 %; dense plan 2 -2 to -5 %. TP2 32K TTFT (unfused MoE path, both orders) -0.8 % and -1.5 % against an older binary without the change (that binary also lacks other later commits, so this is an upper bound).
- **Implementation / evidence:** [core](../src/core/tiled_core.hpp)

<a id="core-load-cohort-schedule"></a>

### Tiled core: the load schedule is a contract trait

**Engine:** `minimax`, `glm` (shared `src/core/tiled_core.hpp`; every non-integer tiled-core plan). **Control:** none. **Default:** on.

The order in which the tiled core issues a stage's raw loads, publishes them to LDS and synchronises the CTA was
written inline in the kernel body. It is now a schedule type named by the contract (`Contract::Schedule`, default
`pipeline::CtaStageAhead<>` in `src/core/load_cohort.hpp`): the schedule states which load cohorts are issued ahead
of the stage's matrix work and how many stages and LDS buffers that keeps live, and the kernel orders its issue,
publish and barrier accordingly. Loads are grouped in two cohorts (activations with their row scales, weights with
their column scales) selected at compile time, so a schedule adds no branch to the kernel.

The default schedule is the one the core already ran: the next stage's loads are issued before the current stage's
matrix work and first read by the LDS store after it. On gfx1151 the 128x128 IU4 plan issues 8 loads after the
barrier, runs its 64 matrix operations and the K64 scale flush with LDS waits only, then stores with one staggered
`s_waitcnt vmcnt` per store and one barrier per stage, in both the GLM and the MiniMax chain kernels. A separate
activation/weight readiness split therefore has nothing left to hide and is not built.

- **Preconditions:** none; code motion behind a compile-time trait.
- **Exactness evidence:** gfx1151 assembly of the tiled-core library unit is instruction-identical before and after (392 kernels). `strix-hip-iu4-load-cohort-tests` pins the I32 group sums and FP32 outputs of gate/up (K 6144, N 1536) and down (K 1536, N 6144) for four groups of 1, 127, 128 and 129 rows, pins LDS bytes, scratch and a VGPR ceiling of the three library instantiations, and requires the same output bits when the weights or all loads are issued late.
- **Off switch:** None (no behaviour change).
- **Measured gain:** none claimed. Routed replay of the fixture (4,096 token rows x top-8 over 288 groups, gate/up + down, 41 interleaved rounds): 24.06 / 23.78 ms before, 23.91 ms after. The same kernel with the weights issued late is +7.3 % slower, with every load issued late +9.1 %: that is what the existing overlap is worth, and it was already in place.
- **Implementation / evidence:** [schedule](../src/core/load_cohort.hpp), [core](../src/core/tiled_core.hpp), [fixture](../tests/hip_iu4_load_cohort_tests.hip)

<a id="mm-pf-gather-tok"></a>

### Prefill MoE token-major gather

**Engine:** `minimax`. **Control:** `STRIX_MMX_PREFILL_GATHER_TOK`. **Default:** 1.

Read each token's input row once for all of its routed experts and the shared expert, instead of once per expert and matrix.

- **Preconditions:** v4 prefill MoE core (the default).
- **Automatic selection:** Resolver supplies 1 only when unset; explicit values win.
- **Fallback notice:** None needed: every row count uses the same kernel; =0 restores the per-pair gather.
- **Exactness evidence:** Exact: tile-major gate/up inputs, down inputs, split partials and outputs byte-identical to the per-pair gather (T 1 to 4096 rows and crafted row counts, single-split fusion off and on, real weights of two layers); prefill state, final rows and tokens identical on both ranks in every PAIR arm at 8K and 32K.
- **Off switch:** STRIX_MMX_PREFILL_GATHER_TOK=0
- **Measured gain:** Gather stage per 4096-row call 6.35 -> 4.14 ms (1024 rows: 1.48 -> 0.99 ms), real weights. Together with the q/k/v item below, two Strix Halo nodes over 2x USB4, fresh process per arm: 8K TTFT -2.3 to -4.3 %, 32K -4.3 to -5.3 %.
- **Implementation / evidence:** [kernel](../src/minimax/moe/mmx_prefill.hip), [resolver](../src/minimax/engine/mm_defaults.cpp), [bench tests](../tests/hip_mmx_moe_bench.hip)

<a id="mm-pf-dense-qkv"></a>

### Prefill q/k/v projections on the v4 core

**Engine:** `minimax`. **Control:** `STRIX_MM_PF_DENSE_QKV`. **Default:** 1.

Run the attention q, k and v projections of a prefill piece as one call on the engine's v4 WMMA core, which decodes each weight tile once per 128 rows and transforms the input once for all three.

- **Preconditions:** Prefill pieces of at least 1024 rows, EXL3 weights of 3, 4, 5, 6 or 8 bits (other widths and smaller pieces keep the library call).
- **Automatic selection:** Resolver supplies 1 only when unset; explicit values win. The o projection stays on the library (slower at 1024 rows on the v4 core).
- **Fallback notice:** None: unsupported shapes silently keep the library call.
- **Exactness evidence:** Exact: q, k, v and o outputs byte-identical to the library GEMM for 9 to 4096 rows (split counts 1 to 32), real weights of two layers; prefill state, final rows and tokens identical on both ranks in every PAIR arm at 8K and 32K.
- **Off switch:** STRIX_MM_PF_DENSE_QKV=0
- **Measured gain:** q+k+v per piece 12.37 -> 7.78 ms at 4096 rows, 2.61 -> 1.96 ms at 1024 rows (k+v alone 5.47 -> 2.09 ms). Together with the token-major gather: 8K TTFT -2.3 to -4.3 %, 32K -4.3 to -5.3 %.
- **Implementation / evidence:** [dense call](../src/minimax/moe/mmx_prefill.hip), [engine site](../src/minimax/engine/engine.hip), [resolver](../src/minimax/engine/mm_defaults.cpp), [bench tests](../tests/hip_mmx_moe_bench.hip)

<a id="mm-pf-router-v2"></a>

### Prefill router, tiled scores

**Engine:** `minimax`. **Control:** `STRIX_MM_PF_ROUTER_ROWS`. **Default:** 32.

Compute the prefill router scores in tiles of 16 rows by 32 experts, so the router weights are read once per 16 rows instead of once per 4 or 8; the expert selection runs as a separate small kernel.

- **Preconditions:** Batch router on (the default) and prefill pieces of 1024 to 4096 rows (other piece sizes keep the 8-row form).
- **Automatic selection:** Resolver supplies 32 only when unset; explicit values win.
- **Fallback notice:** None: every row count uses the same kernels.
- **Exactness evidence:** Exact: routes and weights byte-identical to the fused and 4/8-row forms for every input kind (ties, zeros, denormals, huge values) on the tested boundary and tail row counts; prefill state, final rows and tokens identical on both ranks in every PAIR arm.
- **Off switch:** STRIX_MM_PF_ROUTER_ROWS=8 (previous default) or =4
- **Measured gain:** post-exchange + router per 4096-row piece 5.40 -> 4.82 ms; TTFT 1K -0.9 %, 8K -0.8 % (in-process A/B/A, two Strix Halo nodes).
- **Implementation / evidence:** [router kernels](../src/hip_minimax_moe.hip), [resolver](../src/minimax/engine/mm_defaults.cpp), [router tests](../tests/hip_minimax_moe_tests.hip)

<a id="mm-pf-msa-scratch"></a>

### Prefill MSA scratch for whole pieces

**Engine:** `minimax`. **Control:** `STRIX_MM_PF_MSA_SCRATCH_MB`. **Default:** 1152.

Size the prefill attention scratch so that every 16-row window of a 4096-row piece runs in one batch (512 MiB fitted about 124 windows, so each piece ran three batches, the last one nearly empty).

- **Preconditions:** At least 4 GiB of device memory left after the request; otherwise the former 512 MiB cap is kept with one notice.
- **Automatic selection:** Resolver supplies 1152 only when unset; explicit values (64 to 8192) win.
- **Fallback notice:** One stderr line when the headroom check keeps 512 MiB.
- **Exactness evidence:** Exact: windows are independent, so only the number of launches changes; prefill state, final rows and tokens identical on both ranks in every PAIR arm.
- **Off switch:** STRIX_MM_PF_MSA_SCRATCH_MB=512
- **Measured gain:** Part of the shipping set below (8K -2.4 %, 32K -3.0 %).
- **Implementation / evidence:** [engine](../src/minimax/engine/engine.hip), [resolver](../src/minimax/engine/mm_defaults.cpp)

<a id="mm-pf-dense-o"></a>

### Prefill o projection on the v4 core

**Engine:** `minimax`. **Control:** `STRIX_MM_PF_DENSE_O`. **Default:** 1.

Run the attention output projection of full 4096-row prefill pieces on the engine's v4 WMMA core, like q/k/v.

- **Preconditions:** Exactly 4096-row pieces and EXL3 weights of 3, 4, 5, 6 or 8 bits (otherwise the library call).
- **Automatic selection:** Resolver supplies 1 only when unset; explicit values win.
- **Fallback notice:** None: other pieces silently keep the library call.
- **Exactness evidence:** Exact: o outputs byte-identical to the library GEMM on the tested row counts (9 to 4096); prefill state, final rows and tokens identical on both ranks in every PAIR arm.
- **Off switch:** STRIX_MM_PF_DENSE_O=0
- **Measured gain:** o projection per 4096-row piece 7.89 -> 7.59 ms; part of the shipping set below.
- **Implementation / evidence:** [engine site](../src/minimax/engine/engine.hip), [dense call](../src/minimax/moe/mmx_prefill.hip)

<a id="mm-serve-dspark-stage"></a>
### Served DSpark context rows staged

**Engine:** `minimax` (`strix-minimax-serve`). **Control:** `STRIX_MM_SERVE_DSPARK_STAGE`. **Default:** 1.

Each decode cycle's committed drafter-context rows are staged and appended in one batch by the slot's next draft pass (or after 32 rows) instead of one append per cycle.

- **Preconditions:** A request with a DSpark drafter context (auto-promoted prompts at one request, or DSpark on).
- **Automatic selection:** On unless the variable is 0; with the variable unset, `STRIX_MM_BASELINE=1` turns it off.
- **Fallback notice:** None.
- **Exactness evidence:** Exact: emitted tokens are target-greedy and identical to the request alone in every burst (prose, code and fenced-code prompts, one and two requests, alternating fresh servers); only the drafter context's own bits change; acceptance unchanged.
- **Off switch:** STRIX_MM_SERVE_DSPARK_STAGE=0
- **Measured gain:** Plain cycles with a drafter context 44.3-44.5 -> 42.5-43.0 ms at one request, 58.7-59.7 -> 55.1-56.5 ms at two (DSpark on); default auto with fenced-code prompts 44.3 -> 42.0 ms per cycle (one request). One cycle per 32 rows per slot carries the batched append (~30 ms).
- **Implementation / evidence:** [serve step](../apps/minimax_serve_main.cpp), [drafter staging](../src/minimax/dspark/hip_minimax_dspark.hip)

<a id="mm-pf-table-ring"></a>
### Prefill MoE table ring

**Engine:** `minimax`. **Control:** `STRIX_MM_PF_TABLE_RING`. **Default:** 1 in `strix-minimax-rank`; 0 in `strix-minimax-serve`.

Upload each prefill MoE call's item tables from a ring of pinned slots with per-slot events, so the host does not wait for the previous upload before planning the next call.

- **Preconditions:** The ring is process-wide; one mutex makes reserve -> fill -> copy -> record (and cleanup) one transaction per host thread, as in the dense item staging ring. Qualified in the rank app; serve keeps it off until its served token-id check passes.
- **Automatic selection:** The rank app supplies 1 when unset and `STRIX_MM_BASELINE` is not 1; explicit values win.
- **Fallback notice:** None.
- **Exactness evidence:** Exact: identical table bytes; prefill state, final rows and tokens identical on both ranks at 1K and 8K (in-process A/B/A and fresh-process B A B A).
- **Off switch:** STRIX_MM_PF_TABLE_RING=0
- **Measured gain:** 1K TTFT -0.5 %; 8K not slower (in-process +0.7/+0.9/-1.7 %, fresh-process B 14.30/14.33 s vs A 15.03/14.33 s).
- **Implementation / evidence:** [table ring](../src/minimax/moe/mmx_prefill.hip)

<a id="mm-pf-msa-mode6"></a>

### MSA prefill mode 6

**Engine:** `minimax`. **Control:** `STRIX_MM_PF_MSA_REWORK`. **Default:** 6.

Mode 5 evaluates two heads' probabilities in one packed exponential; mode 6 also computes each 16-key tile's two running-max corrections in the spare lanes of that same evaluation instead of in two separate scalar evaluations.

- **Preconditions:** Supported MSA prefill shapes (as mode 5).
- **Automatic selection:** Resolver supplies 6 only when unset; explicit values win.
- **Fallback notice:** As mode 5.
- **Exactness evidence:** Exact: the fused MSA unit suite compares every partial, score, index and output byte of every rework mode (over 10,000 cases, both PV paths, dense and sparse, scratch sizes, graph replay); prefill state and final rows identical on both ranks in an in-process 5-vs-6 PAIR gate.
- **Off switch:** STRIX_MM_PF_MSA_REWORK=5 (previous default), =3, =0 (original)
- **Measured gain:** 8K TTFT in-process A/B/A vs mode 5: -1.6 / 0.0 / 0.0 % (not slower); producer fixture within noise at small row counts.
- **Implementation / evidence:** [kernel](../src/minimax/attn/msa_fused.hip), [tests](../tools/bench/minimax/msa_fused_tests.hip)

<a id="mm-pf-msa-mode7"></a>

### MSA prefill mode 7

**Engine:** `minimax`. **Control:** `STRIX_MM_PF_MSA_REWORK`. **Default:** 7.

Mode 6 writes per-chunk partials and combines them in a second launch; mode 7 runs the same producer and lets the last chunk block of each (row, group) take an atomic ticket and combine the partials itself, with the same expressions in the same ascending order, so the separate combine launch disappears.

- **Preconditions:** Supported MSA prefill shapes (as mode 6).
- **Automatic selection:** Resolver supplies 7 only when unset; explicit values win.
- **Fallback notice:** As mode 6.
- **Exactness evidence:** Exact: the fused MSA unit suite compares every partial, score, index and output byte of modes 0..7 (both PV paths, dense and sparse, scratch sizes, graph replay); prefill state and final rows identical on both ranks in a 6-vs-7 PAIR A/B.
- **Off switch:** STRIX_MM_PF_MSA_REWORK=6 (previous default), =5, =3, =0 (original)
- **Measured gain:** attend call -8.3 % at 28672 rows x 4096 keys (faster at every fixture shape); TTFT bracketed in-process A/B vs mode 6 8K -5.0 % (-0.78 s), 16K -3.0 % (-0.93 s); 32K fresh process 6/7/6 + 7/6/7 -2.4 % (-1.59 s), result hash identical on both ranks.
- **Implementation / evidence:** [kernel](../src/minimax/attn/msa_fused.hip), [tests](../tools/bench/minimax/msa_fused_tests.hip)

<a id="mm-pf-msa-mode8"></a>

### MSA prefill mode 8

**Engine:** `minimax`. **Control:** `STRIX_MM_PF_MSA_REWORK`. **Default:** 10 (mode 8 is the previous default; see [mode 10](#mm-pf-msa-mode10)).

Mode 7 reduces the 16-key tile maximum through LDS; mode 8 keeps everything else of mode 7 and computes that maximum as a ds_swizzle lane tree inside the wave. Max is exact and order-free, so every score, partial and output is the same bit pattern.

- **Preconditions:** Supported MSA prefill shapes (as mode 7).
- **Automatic selection:** Resolver supplies 8 only when unset; explicit values win.
- **Fallback notice:** As mode 6.
- **Exactness evidence:** Exact: the fused MSA unit suite compares every partial, score, index and output byte of modes 0..9 (both PV paths, dense and sparse, whole tiles, quad-boundary ties and all -inf K tiles); prefill result hash identical on both ranks in a 7-vs-8 PAIR A/B.
- **Off switch:** STRIX_MM_PF_MSA_REWORK=7 (previous default), =6, =5, =3, =0 (original)
- **Measured gain:** TTFT in-process A/B vs mode 7 8K -2.6 %, 16K -0.5 %; 32K fresh process 8/7/8 + 7/8/7 -2.6 % (-1.67 s), result hash identical on both ranks.
- **Implementation / evidence:** [kernel](../src/minimax/attn/msa_fused.hip), [tests](../tools/bench/minimax/msa_fused_tests.hip)

<a id="mm-pf-msa-mode10"></a>

### MSA prefill mode 10

**Engine:** `minimax`. **Control:** `STRIX_MM_PF_MSA_REWORK`. **Default:** 10.

Mode 10 runs the chunk loop inside each block: the block list and the per-chunk partials are staged in LDS and combined in the same block, so no global partials buffer is written or read. Valid values are 0..10; mode 9 is a DPP diagnostic and is never selected automatically.

- **Preconditions:** Supported MSA prefill shapes (as mode 8).
- **Automatic selection:** Resolver supplies 10 only when unset; explicit values win.
- **Fallback notice:** As mode 6.
- **Exactness evidence:** Exact: prefill state and final-row hashes identical in every arm on both ranks.
- **Off switch:** STRIX_MM_PF_MSA_REWORK=8 (previous default), =7, =6, =5, =3, =0 (original)
- **Measured gain:** Not stated here.
- **Implementation / evidence:** [kernel](../src/minimax/attn/msa_fused.hip), [tests](../tools/bench/minimax/msa_fused_tests.hip)

<a id="mm-usb4-caps"></a>

### USB4 transport capabilities

**Engine:** `minimax`. **Control:** `STRIX_MM_USB4_CAPS`. **Default:** all capabilities on a negotiated USB4 transport.

Comma list of `streams`, `joint`, `ready`, `deferred-crc`, `chunks`, `crc-overlap`, `gpu-lean` (stream table, joint calibration, staged readiness, deferred CRC, host chunk default, host CRC overlap default, GPU queue lean). The selection travels in the CRC-covered pairing hello/plan version field, with no extra frame or byte.

- **Preconditions:** USB4 transport; both ranks set the same list. Applies to `strix-minimax-rank` and the serve path.
- **Automatic selection:** Unset selects every capability on `usb4-auto` / `usb4gpu` and none on other transports.
- **Fallback notice:** None; a rank mismatch, an unknown name, or an explicit list on a non-USB4 transport is refused.
- **Exactness evidence:** Transport organization only, no arithmetic; host parity of the rank and serve masks. Pair identity and timing of the full mask are pending.
- **Off switch:** `STRIX_MM_USB4_CAPS=none` (or empty); `STRIX_MM_BASELINE=1`.
- **Measured gain:** Not stated here.
- **Implementation / evidence:** [MiniMax README](models/minimax-m3.1/README.md#minimax-pair)

<a id="mm-rank-pfx"></a>

### GPU-gated prefill exchange in the rank app

**Engine:** `minimax` (`strix-minimax-rank`). **Control:** `STRIX_MM_PFX`. **Default:** on.

The rank app now switches on its prefill exchange module, whose copy kernels and stream waits move each prefill partial without blocking the host (previously constructed but off).

- **Preconditions:** Host-path USB4 transport (including the host side of `usb4gpu`; other transports keep it constructed but off). The rank app retains PFX when a GPU-direct communicator is present: modules borrow the host transport between complete communicator exchanges. The serve app does not use the module yet: it would disable nested serving.
- **Automatic selection:** Unset = on; `load` = constructed and off; `off` = not constructed.
- **Fallback notice:** Startup line names the module state.
- **Exactness evidence:** Exact: prefill state, final rows and tokens identical on both ranks in-process (1K, 8K) and across fresh processes in any order.
- **Off switch:** STRIX_MM_PFX=load (previous default) or =off; STRIX_MM_BASELINE=1 also leaves it loaded but off
- **Measured gain:** TTFT 1K -3.5 %, 8K -1.5 % (in-process A/B/A, two Strix Halo nodes).
- **Implementation / evidence:** [rank app](../apps/minimax_rank_main.cpp), [module](../src/minimax/pfx/pf_exchange.hpp)

<a id="mm-pf-set-20261102"></a>

### Prefill shipping set: router, MSA scratch, o projection, rank exchange

Measured together on two Strix Halo nodes, fresh process per arm, previous defaults vs the five rows above (mode 6 measured separately): 8K TTFT -2.4 % (14.41 -> 14.06 s), 32K -3.0 % (68.08 -> 66.01 s); prefill state, final rows and tokens identical to the published references on both ranks in every arm.

<a id="mm-moe-gu-interleave"></a>

### Decode MoE gate/up interleave

**Engine:** `minimax`. **Control:** `STRIX_MMX_MOE_GU_INTERLEAVE`. **Default:** 1 via the engine resolver; raw-library unset is 0.

At eight decode rows, schedule the gate and up projection tiles of each expert interleaved instead of as separate matrix planes; every dot, split and finish order is unchanged.

- **Preconditions:** Eight-row decode steps using the v4 gate/up launcher, with or without router/shared overlap.
- **Automatic selection:** Resolver supplies 1 only when unset; explicit values win.
- **Fallback notice:** Other batch sizes keep the existing schedule; invalid explicit settings fail validation.
- **Exactness evidence:** Published same-identity qualification: Decode MoE measurement: bitwise (610 N/U/S cases, every row == alone), B8 gate/up interleave diverse U8-32 -1.5..-3 %, B1/B4 unchanged; repeat golden-logit/token/state and relevant exchange gates for the chosen workload.
- **Off switch:** STRIX_MMX_MOE_GU_INTERLEAVE=0
- **Measured gain:** Decode MoE measurement: bitwise (610 N/U/S cases, every row == alone), B8 gate/up interleave diverse U8-32 -1.5..-3 %, B1/B4 unchanged
- **Implementation / evidence:** [38-item resolver](../src/minimax/engine/mm_defaults.cpp), [rank gates](../apps/minimax_rank_main.cpp)

<a id="mm-moe-single"></a>

### Decode MoE singleton reader

**Engine:** `minimax`. **Control:** `STRIX_MMX_MOE_SINGLE`. **Default:** 1 via the engine resolver; raw-library unset is 0.

At eight decode rows with many experts used by a single row, read those experts through a one-row coalesced reader chosen on the device per step; the arithmetic contract is unchanged.

- **Preconditions:** Eight-row v4 decode steps, Depth=4, narrow W=4, K3 routed matrices, at least 25 distinct routed experts and 18 used by one row; with or without overlap.
- **Automatic selection:** Resolver supplies 1 only when unset; explicit values win.
- **Fallback notice:** Depth=8/12, shared/reused slots, K5, wide columns, W=8 and ineligible N/U/S keep the existing reader; invalid explicit settings fail validation.
- **Exactness evidence:** Published same-identity qualification: Decode MoE measurement: bitwise (610 N/U/S cases, every row == alone), B8 U>=25 singleton reader -3 %, B1/B4 unchanged; repeat golden-logit/token/state and relevant exchange gates for the chosen workload.
- **Off switch:** STRIX_MMX_MOE_SINGLE=0
- **Measured gain:** Decode MoE measurement: bitwise (610 N/U/S cases, every row == alone), B8 U>=25 singleton reader -3 %, B1/B4 unchanged
- **Implementation / evidence:** [38-item resolver](../src/minimax/engine/mm_defaults.cpp), [rank gates](../apps/minimax_rank_main.cpp)

<a id="mm-moe-down-split"></a>

### Decode MoE down partials and ordered finish

**Engine:** `minimax`. **Control:** `STRIX_MMX_MOE_DOWN_SPLIT`. **Default:** 1 via the engine resolver; raw-library unset is 0.

At four decode rows, the v4 down launch writes only its split partials and one stream-ordered 48-CTA launch does the finish and fixed-order combine (+ shared) and publishes the exchange message, removing the per-tile last-arrival counters; the arithmetic contract is unchanged.

- **Preconditions:** Four-row v4 decode steps on the wide W=4 Depth=4 path (the resolver default WIDE=2).
- **Automatic selection:** Resolver supplies 1 only when unset; 1 selects the split only at the measured B4 wide W4 Depth4 regime (host-known, no synchronisation to read U/S); 2 forces it on every v4 down (diagnostic); explicit values win.
- **Fallback notice:** B1, B2, B3, B5-B8, narrow, W=8 and Depth=8/12 keep the fused last-arrival finish at 1; invalid explicit settings fail validation.
- **Exactness evidence:** hip_mmx_moe_bench --diverse --test: 610 N/U/S cases, IL/SINGLE x DOWN 0/1/2 output/workspace/routes bitwise, repeated calls, every row == alone; same partial scratch, ascending split sum, H128/scales, ascending-expert fmaf, shared add; repeat golden-logit/token/state gates for the chosen workload.
- **Off switch:** STRIX_MMX_MOE_DOWN_SPLIT=0
- **Measured gain:** Decode MoE measurement (five fresh processes OFF/ON/OFF/ON/OFF, 16 samples/cell) B/A at B4: U4/S0 0.986/0.986, U8/S0 0.993/0.989, U12/S8 0.991/0.997, U16/S16 0.986/1.000; B1 1.001/1.004 and B8 mixed stay off
- **Implementation / evidence:** [38-item resolver](../src/minimax/engine/mm_defaults.cpp), [rank gates](../apps/minimax_rank_main.cpp)

<a id="mm-attend-diet"></a>

### Decode attention 32 KB LDS footprint

**Engine:** `minimax`. **Control:** `STRIX_MM_ATTEND_DIET`. **Default:** 1 via the engine resolver; raw-library unset is 0.

On two single-row sparse decode sequences at 8K positions or more, the v3 attend launches with its actual 32 KB dynamic LDS (K/V tile unioned with the selection scratch) instead of the 43008-byte floor, so four 16-wave blocks share a WGP; kernel and arithmetic are unchanged.

- **Preconditions:** Decode steps with two sequences of one row each, both past 8191 positions (sparse), and a selection scratch that fits the 32 KB tile.
- **Automatic selection:** Resolver supplies 1 only when unset; the engine sets the per-call view flag only on route::attend_n2_sparse grids; when STRIX_MM_ATTEND4_DECODE selects v4 there, v4 takes precedence; explicit values win.
- **Fallback notice:** N1, N4, N8, verify windows, dense steps (below 2048) and 2K-8K positions keep the 42 KB footprint (1K N8 96.4 -> 103.6, 1K W8 77.9 -> 83.1, 8K N4 127.7 -> 134.4 us were slower).
- **Exactness evidence:** msa_fused_tests run_case: v2/v3 lds_diet at every head split bitwise vs the current kernels (attention, caches, selection, partials); allocation-only change.
- **Off switch:** STRIX_MM_ATTEND_DIET=0
- **Measured gain:** Same binary/process bench on current main kernels (msa_fused_tests, STRIX_MMATTN_BENCH_DIET=1, graph, cache rotation; v3-full / v3 32 KB diet / v4 one head per wave): sparse N2/W1 8K 74.4 / 69.9 / 71.0, 32K 133.5 / 130.7 / 131.4, 128K 343.1 / 342.1 / 342.6 us/layer; the diet is chosen first. Controls: 8K N4 v3-full 122.8 vs diet 129.3 (stays v3). Earlier t9: 8K 83.9 -> 76.2 us
- **Implementation / evidence:** [38-item resolver](../src/minimax/engine/mm_defaults.cpp), [rank gates](../apps/minimax_rank_main.cpp)

<a id="mm-attend4-decode"></a>

### Decode attention v4, one head per wave

**Engine:** `minimax`. **Control:** `STRIX_MM_ATTEND4_DECODE`. **Default:** 1 via the engine resolver; raw-library unset is 0.

On two single-row sparse decode sequences at 8K positions or more, decode attention launches the v4 attend (all 16 heads of a KV head per block, one head per wave sharing each K/V LDS read, dynamic LDS at its real size) instead of v3; arithmetic is unchanged.

- **Preconditions:** Decode steps with two sequences of one row each, both past 8191 positions (sparse).
- **Automatic selection:** Resolver supplies 1 only when unset; the engine selects v4 hpw1 per step only on route::attend_n2_sparse grids, before the LDS diet; explicit values win.
- **Fallback notice:** N1, N4, N8, verify windows, dense steps and 2K-8K positions keep v3 (1K N1 25.3 -> 28.5, 1K N8 92.3 -> 103.9, 8K N4 122.0 -> 133.6 us were slower with v4-h2); prefill keeps STRIX_MM_PF_ATTEND4.
- **Exactness evidence:** msa_fused_tests run_case: v4 heads_per_wave 1/2/4 bitwise vs the current kernels (attention, caches, selection, partials) on every decode case.
- **Off switch:** STRIX_MM_ATTEND4_DECODE=0
- **Measured gain:** Used on the same grids only when STRIX_MM_ATTEND_DIET=0 (the diet is faster there): same-binary bench v3-full / v4 one head per wave 8K 74.4 / 71.0, 32K 133.5 / 131.4, 128K 343.1 / 342.6 us/layer; earlier t12 8K 78.6 -> 75.2 us
- **Implementation / evidence:** [38-item resolver](../src/minimax/engine/mm_defaults.cpp), [rank gates](../apps/minimax_rank_main.cpp)

<a id="mm-select-once"></a>

### Decode top-k selection once per (row, KV head)

**Engine:** `minimax`. **Control:** `STRIX_MM_SELECT_ONCE`. **Default:** 1 via the engine resolver; raw-library unset is 0.

On sparse decode calls of four rows or more at 16K positions or more, one selection launch per (row, KV head) computes the top-k block list and the attend launch reads it, instead of every selecting chunk block of the attend launch repeating the same selection. Same order keys, same top-k, same ascending compaction with the newest block last: the block lists and every output are unchanged.

- **Preconditions:** Sparse decode calls with at least four rows (users or verify-window rows), every row at 16,384 positions or more.
- **Automatic selection:** Resolver supplies 1 only when unset; the engine sets the per-call view flag only on route::select_once calls; explicit values win.
- **Fallback notice:** Calls of one to three rows and calls with a row below 16K positions keep the selection inside the attend launch (the extra launch costs more there: 8K / 32K / 128K N1 49.6 -> 53.7, 80.3 -> 84.0, 187.5 -> 193.8 us; 8K N4 123.1 -> 124.4 us); dense calls have no selection.
- **Exactness evidence:** msa_fused_tests run_case: select_once with v3, the LDS diet and v4 one / two heads per wave bitwise vs the current kernels (attention, caches, scores, selection) on every decode case.
- **Off switch:** STRIX_MM_SELECT_ONCE=0
- **Measured gain:** Same-binary bench, index + attend per layer and rank, v3 / select once: 32K N8 455.3 / 436.0 and 453.2 / 433.5, 32K N4 241.5 / 237.1, 32K verify windows of 8 / 4 rows 220.4 / 206.4 and 141.0 / 136.0, 128K N8 1304.7 / 1286.2 us
- **Implementation / evidence:** [resolver](../src/minimax/engine/mm_defaults.cpp), [MSA tests](../tools/bench/minimax/msa_fused_tests.hip)

<a id="mm-pfx-chunk"></a>

### Prefill exchange chunk size 4 MiB

**Engine:** `minimax`. **Control:** `STRIX_MM_PFX_CHUNK` (bytes, multiple of 64 in [64 KiB, 64 MiB], both ranks the same). **Default:** 4 MiB (was 1 MiB).

The pair prefill exchange sends each message as a run of synchronous transport calls of one chunk each. At 1 MiB per call the exposed exchange wait at 4K implies about 35 Gb/s per direction; 4 MiB calls reach about 37. The chunk size only changes how the same bytes are cut into calls: same order, same CRC trailer per chunk, same received bytes.

- **Preconditions:** Pair (two-rank) MiniMax prefill; both ranks run the same default or the same explicit value (the handshake checks it).
- **Fallback notice:** 16 MiB measured no better than 4 MiB (1,024 tokens 2.465 s = 415.4 tok/s, 4,096 tokens 9.112 s = 449.5 tok/s, 8,192 tokens 13.900 s = 589.3 tok/s); at 8K the exchange is already hidden behind compute, so the chunk size does not change TTFT.
- **Exactness evidence:** Pair prefill at 1K / 4K / 8K with chunks 1 / 16 / 4 / 1 MiB in fresh processes: prefill state and final-row digests identical in every arm on both ranks.
- **Off switch:** STRIX_MM_PFX_CHUNK=1048576
- **Measured gain:** TTFT 1,024 tokens 2.469 -> 2.423 s (414.8 -> 422.6 tok/s, -1.9 %), 4,096 tokens 9.168 -> 9.025 s (446.8 -> 453.9 tok/s, -1.5 %), 8,192 tokens 13.817 / 13.874 -> 13.874 s (592.9 / 590.5 -> 590.5 tok/s, unchanged)
- **Implementation / evidence:** [exchange options](../src/minimax/pfx/pf_exchange.hpp), [exchange tests](../tests/hip_mm_pfx_tests.hip)

<a id="mm-pfx-joined"></a>

### Prefill exchange joined frame

**Engine:** `minimax`. **Control:** `STRIX_MM_PFX_JOINED` (both ranks the same). **Default:** 1.

A prefill exchange message used to be three rendezvous: a header exchange, the chunk exchanges, then a CRC-list exchange. The joined frame carries the identity record behind the last chunk, and with CRC and two or more chunks the CRC list as well, so a message of N chunks is N transport exchanges instead of N + 2 (a one-chunk message with CRC keeps its CRC-list exchange: N + 1). The framing lives in the shared transport code (`src/xport/framed_exchange.hpp`), which also serializes the original form byte for byte; the two ranks agree on the form once, in a hello at the first message, and the joined form is used only when both offer it. Payload bytes, chunk cuts, per-chunk CRCs and validation before consumption are unchanged.

- **Preconditions:** Pair (two-rank) MiniMax prefill; both ranks run the same value (with 0 there is no hello, so a mixed pair fails at the first message instead of exchanging garbage).
- **Exactness evidence:** Host tests compare the original form against a frozen copy of the previous serializer byte for byte and check the joined form's identity, CRC list and mismatch detection; device exchange tests pass in both forms.
- **Off switch:** STRIX_MM_PFX_JOINED=0
- **Measured gain:** Two fewer transport exchanges per message (26 -> 24 for a 4K-token message of 24 chunks); the per-partial trailer no longer allocates two vectors.
- **Implementation / evidence:** [framed exchange](../src/xport/framed_exchange.hpp), [exchange options](../src/minimax/pfx/pf_exchange.hpp), [framing tests](../tests/xport_minimax_pfx_tests.cpp), [exchange tests](../tests/hip_mm_pfx_tests.hip)

<a id="mm-pf-idx-tile"></a>

### MSA prefill index query tiles

**Engine:** `minimax`. **Control:** `STRIX_MM_PF_IDX_TILE`. **Default:** 1.

Reuse each loaded index-key tile across consecutive prefill query windows when scoring MSA blocks; the score arithmetic is unchanged.

- **Preconditions:** Prefill chunks larger than eight rows past the 2048-position dense prefix.
- **Automatic selection:** Resolver supplies 1 only when unset; explicit values win. `STRIX_MM_PF_IDX_ROWS` (16, 32 or 64; default 64) sets the query tile; 64 runs the Q64 macrotile kernel (one key-tile load per 64 queries).
- **Fallback notice:** Shorter chunks and the dense prefix keep the per-window index path; invalid explicit settings fail validation.
- **Exactness evidence:** Published same-identity qualification: Prefill index measurement: exact (state/final rows identical), index scoring 8K -6.7 %, 32K -6.4 %; TTFT 8K -1.9 %, 32K -0.6 %, 1K neutral; repeat golden-logit/token/state and relevant exchange gates for the chosen workload.
- **Off switch:** STRIX_MM_PF_IDX_TILE=0
- **Measured gain:** Prefill index measurement: exact (state/final rows identical), index scoring 8K -6.7 %, 32K -6.4 %; TTFT 8K -1.9 %, 32K -0.6 %, 1K neutral
- **Implementation / evidence:** [38-item resolver](../src/minimax/engine/mm_defaults.cpp), [rank gates](../apps/minimax_rank_main.cpp)

<a id="mm-pf-idx-rows"></a>

### MSA prefill index Q64 macrotiles

**Engine:** `minimax`. **Control:** `STRIX_MM_PF_IDX_ROWS`. **Default:** 64.

Score 64 prefill queries per loaded index-key tile in four 16-query subtiles; every dot, reduction, maximum and selection step is unchanged.

- **Preconditions:** Index query tiles on (`STRIX_MM_PF_IDX_TILE=1`, the default) and prefill chunks larger than eight rows past the 2048-position dense prefix.
- **Automatic selection:** Resolver supplies 64 only when unset; explicit values win (16, 32 or 64).
- **Fallback notice:** Invalid explicit settings fail validation.
- **Exactness evidence:** Published same-identity qualification: Prefill index measurement: exact (state/final rows identical), Q64 vs Q32 index scoring 8K -35 %, 32K -28 %; TTFT 8K -1.5 %, 32K -1.8 %, 1K neutral; fused MSA unit tests byte-compare Q64 against the default and Q32 paths.
- **Off switch:** STRIX_MM_PF_IDX_ROWS=32
- **Measured gain:** Prefill index measurement: exact (state/final rows identical), Q64 vs Q32 index scoring 8K -35 %, 32K -28 %; TTFT 8K -1.5 %, 32K -1.8 %, 1K neutral
- **Implementation / evidence:** [38-item resolver](../src/minimax/engine/mm_defaults.cpp), [rank gates](../apps/minimax_rank_main.cpp)

<a id="mm-pf-moe-pipe"></a>

### MoE prefill pipeline

**Engine:** `minimax`. **Control:** `STRIX_MMX_PREFILL_PIPE`. **Default:** 1.

Pipeline compatible expert prefill work.

- **Packed MoE decode (default on):** `STRIX_PF_P1` bit 0 (default `=1`; `=0` restores the scalar decode) selects packed MUL1 decode on existing MiniMax PAIR/PIPE kernels; restart both ranks; Simplify and other routes retain their arithmetic; bitwise-equal to the scalar decode (exhaustive 65,536-state check, K3..K6; MiniMax 8K and 32K state/tokens unchanged); PAIR -2.3 %, PIPE -4.0 %, 8K TTFT -1.3 %; VGPR 247 -> 239.

- **Preconditions:** Supported prefill expert core and ordered workspace ownership.
- **Automatic selection:** Resolver supplies 1 only when unset; explicit values win. Shape/core dispatch determines actual use.
- **Fallback notice:** Unsupported operator geometry keeps its supported dispatch without a universal decline notice; invalid explicit settings fail validation.
- **Exactness evidence:** Published same-identity qualification: Prefill measurement: exact, 8K B/A 0.973 / 0.935 / 0.924; repeat golden-logit/token/state and relevant exchange gates for the chosen workload.
- **Off switch:** STRIX_MMX_PREFILL_PIPE=0
- **Measured gain:** Prefill measurement: exact, 8K B/A 0.973 / 0.935 / 0.924
- **Implementation / evidence:** [38-item resolver](../src/minimax/engine/mm_defaults.cpp), [rank gates](../apps/minimax_rank_main.cpp)

<a id="mm-pf-kv-tile"></a>

### Automatic KV tile

**Engine:** `minimax`. **Control:** `STRIX_MM_PF_KV_TILE`. **Default:** auto.

On the library GEMM route, `off` uses Trellis policy and an integer in
`0..7` requests a fixed configuration. `auto` requests configuration 7
(32 × 128) below 2,048 submitted rows and configuration 1 (64 × 128) from
2,048 rows. The override applies only to the K and V submissions above
eight rows. Trellis checks geometry and retains its standard policy when a
configuration does not fit. The requested tile changes the output grid.
The split count, K16 accumulation order, and reduction order follow the
original GEMM contract.

The [Trellis WMMA extension](../support/trellis/README.md) provides the
thread-local override and reports the configuration on a successful
submission. An older linked archive prints that the extension is unavailable
and executes its standard GEMM policy.

Run `--ab pfkvtile:PROMPT.u32:BLOCK` with `STRIX_MM_AB_KVTILE=auto,7` for a
direct comparison. A single value keeps `off` as arm A. Both ranks must
verify the tile used for each requested K/V pair as well as matching state
and final rows. Choose GEMM pieces above eight rows and use
`STRIX_MM_PF_DENSE_QKV=0` for the library route. The invariant schedule takes
the native core when the library split differs from the fixed split.

<a id="glm-pf-kv-tile"></a>

### Pinned GLM latent KV tile

`STRIX_GLM_PF_KV_TILE=off|auto|0..7` uses the same selection and receipt for
the MLA `kv_a` projection on the opt-in `STRIX_GLM_PF_TIERB=wmma` path. It
defaults to `off`. Compare against the same pinned WMMA identity and split
count. The GLM exact GEMV route and DS41 `dense_r1` and GEMV plans submit
up to eight rows and use their own kernels.

<a id="mm-pf-tx-uncached"></a>

### Uncached prefill TX

**Engine:** `minimax`. **Control:** `STRIX_MM_PF_TX_UNCACHED`. **Default:** 1.

Avoid cache pollution in prefill exchange sends.

- **Preconditions:** Prefill module route and uncached TX allocation support.
- **Automatic selection:** Resolver supplies 1 only when unset; explicit values win. Shape/core dispatch determines actual use.
- **Fallback notice:** Unavailable uncached TX allocation prints `mmpfx: uncached TX slots unavailable ...; TX stays host-coherent`; retain the coherent buffer.
- **Exactness evidence:** Published same-identity qualification: Prefill exchange measurement: exact, exchange-send 0.23 -> 0.002 s GPU, ~1.3 % (prefill module route); repeat golden-logit/token/state and relevant exchange gates for the chosen workload.
- **Off switch:** STRIX_MM_PF_TX_UNCACHED=0
- **Measured gain:** Prefill exchange measurement: exact, exchange-send 0.23 -> 0.002 s GPU, ~1.3 % (prefill module route)
- **Implementation / evidence:** [38-item resolver](../src/minimax/engine/mm_defaults.cpp), [rank gates](../apps/minimax_rank_main.cpp)

<a id="mm-dist-crc-parallel"></a>

### Parallel host CRC

**Engine:** `minimax`. **Control:** `STRIX_DIST_CRC_PARALLEL`. **Default:** 1.

Compute host transport CRC on workers.

- **Preconditions:** Host exchange route; preserve compatible settings across ranks.
- **Automatic selection:** Resolver supplies 1 only when unset; explicit values win. Shape/core dispatch determines actual use.
- **Fallback notice:** Unsupported operator geometry keeps its supported dispatch without a universal decline notice; invalid explicit settings fail validation.
- **Exactness evidence:** Published same-identity qualification: Host transport measurement: ABA x3 TTFT 1K -12.8 %, decode -1 %, bits unchanged; repeat golden-logit/token/state and relevant exchange gates for the chosen workload.
- **Off switch:** STRIX_DIST_CRC_PARALLEL=0
- **Measured gain:** Host transport measurement: ABA x3 TTFT 1K -12.8 %, decode -1 %, bits unchanged
- **Implementation / evidence:** [38-item resolver](../src/minimax/engine/mm_defaults.cpp), [rank gates](../apps/minimax_rank_main.cpp)

<a id="mm-dist-host-crc-overlap"></a>

### Host CRC overlap

**Engine:** `minimax`. **Control:** `STRIX_DIST_HOST_CRC_OVERLAP`. **Default:** 1.

Overlap host CRC and transport work.

- **Preconditions:** Host exchange route; integrity checks enabled.
- **Automatic selection:** Resolver supplies 1 only when unset; explicit values win. Shape/core dispatch determines actual use.
- **Fallback notice:** Unsupported operator geometry keeps its supported dispatch without a universal decline notice; invalid explicit settings fail validation.
- **Exactness evidence:** Published same-identity qualification: Host transport measurement: ABA x3 TTFT 1K -12.8 %, decode -1 %, bits unchanged; repeat golden-logit/token/state and relevant exchange gates for the chosen workload.
- **Off switch:** STRIX_DIST_HOST_CRC_OVERLAP=0
- **Measured gain:** Host transport measurement: ABA x3 TTFT 1K -12.8 %, decode -1 %, bits unchanged
- **Implementation / evidence:** [38-item resolver](../src/minimax/engine/mm_defaults.cpp), [rank gates](../apps/minimax_rank_main.cpp)

<a id="mm-dist-host-chunk"></a>

### Host transfer chunks

**Engine:** `minimax`. **Control:** `STRIX_DIST_HOST_CHUNK_BYTES`. **Default:** 1048576.

Send host transport in 1 MiB pieces.

- **Preconditions:** Host exchange route with chunk support.
- **Automatic selection:** Resolver supplies 1048576 only when unset; explicit values win. Shape/core dispatch determines actual use.
- **Fallback notice:** Unsupported operator geometry keeps its supported dispatch without a universal decline notice; invalid explicit settings fail validation.
- **Exactness evidence:** Published same-identity qualification: Host transport measurement: ABA x3 TTFT 1K -12.8 %, decode -1 %, bits unchanged; repeat golden-logit/token/state and relevant exchange gates for the chosen workload.
- **Off switch:** STRIX_DIST_HOST_CHUNK_BYTES=0
- **Measured gain:** Host transport measurement: ABA x3 TTFT 1K -12.8 %, decode -1 %, bits unchanged
- **Implementation / evidence:** [38-item resolver](../src/minimax/engine/mm_defaults.cpp), [rank gates](../apps/minimax_rank_main.cpp)

<a id="mm-routes"></a>

### Decode and prefill exchange routes

**Engine:** `minimax`. **Control:** `STRIX_MM_XFER; STRIX_MM_PFX; STRIX_MM_PF_INTERLEAVE`. **Default:** XFER on, PFX loaded, interleave on.

Use the host-path decode exchange module, load the prefill exchange module, and interleave prefill chunks over the selected exchange.

- **Preconditions:** Two compatible ranks on a host exchange route; module loads are skipped with GPU-direct transport.
- **Automatic selection:** Unset XFER loads/uses decode exchange. Unset PFX loads the module; explicit PFX=on installs it. Interleave uses the installed module or communicator; =comm forces the communicator.
- **Fallback notice:** GPU-direct keeps its communicator route; startup prints the module/route selection. Invalid route values fail validation.
- **Exactness evidence:** Same token IDs, K/V/index state and terminal rows in prefill qualification; retain protocol integrity gates.
- **Off switch:** STRIX_MM_XFER=off; STRIX_MM_PFX=off; STRIX_MM_PF_INTERLEAVE=off (one at a time)
- **Measured gain:** Interleaving: 8K TTFT 40.0 -> 35.4 s; 1K inert

### Prefill group width

**Engine:** `minimax`. **Control:** `STRIX_MM_PF_GROUP` (2..8), `STRIX_MM_PFX_DEPTH`. **Default:** group 4, exchange depth 4 (shared policy `include/strix/pair/prefill_group.hpp`).

Interleave up to 8 forward chunks (`--max-rows` 4096 each) of one prompt as one layer-major group, so per-layer work that does not depend on the rows (the FAST_I4 layer-slot conversion) runs once per group: at the default a 32K prompt converts each MoE layer twice instead of four times; `STRIX_MM_PF_GROUP=8 STRIX_MM_PFX_DEPTH=8` makes it once.

- **Preconditions:** The width is clamped to the prompt's chunk count (an 8K prompt is a group of 2 as before) and to the prefill exchange depth; each extra chunk of width costs four `--max-rows` x hidden FP32 row buffers per rank (0.8 GiB at width 4, 2.4 GiB at width 8) and one TX / RX exchange slot.
- **Automatic selection:** Unset = 4. An explicit narrower `STRIX_MM_PFX_DEPTH` lowers the default width with a notice; an explicit `STRIX_MM_PF_GROUP` above the depth is an error.
- **Fallback notice:** `mm rank N: prefill group width W (STRIX_MM_PFX_DEPTH)` when the depth narrows the default.
- **Exactness evidence:** 32K FAST_I4 chain, group 4 vs 2: identical state / final-rows / result hashes, ranks agree, same tokens; prefix-cache reuse alignment stays 2 chunks.
- **Off switch:** STRIX_MM_PF_GROUP=2 (previous default)
- **Measured gain:** MiniMax M3.1 FAST_I4 32K TTFT, TP2 USB4, ABAB both orders: group 4 vs 2: 55.0 / 54.5 s -> 52.2 / 51.7 s (-5.1 %); group 8 vs 2: 55.5 / 55.2 s -> 52.5 / 51.4 s (-6.1 %, not distinguishable from 4, hence the default 4); 8K unchanged by construction; decode unchanged (46.1-46.5 ms/token at 32K ctx in all arms).

<a id="mm-pf-moe-group"></a>
### Prefill group-wide EXL3 MoE call

**Engine:** `minimax`. **Control:** `STRIX_MM_PF_MOE_GROUP` (0 = automatic, 1 = one call per chunk, 2..8 chunks per call). **Default:** automatic (shared policy `include/strix/pair/prefill_group.hpp`): calls of half the group for a prefill group of 8 chunks, one call per chunk otherwise.

Run the EXL3 MoE of a layer once for several chunks of the prefill group, so an expert's weights are decoded once for those chunks' rows. The plan merges an expert's rows per K-split class of their own chunk (the split count follows the rows an expert holds in a chunk), so every row keeps its per-chunk arithmetic.

- **Preconditions:** Device-planned EXL3 MoE layers (not the FAST_I4 chain layers); every chunk of a call at least 97 rows; outputs written in place into the exchange TX slots or per-member partials. A call of W chunks needs its own workspace (3.94 GiB at 2 x 4096 rows, 6.40 GiB at 4 x 4096 rows per rank), allocated at start-up only when the width can exceed 1.
- **Automatic selection:** A call sends all its chunks' partials at once; another sub-group's compute must cover those transfers. Unset: width 4 for `STRIX_MM_PF_GROUP=8` on prompts of 8 chunks, 1 at the default group 4 and for shorter prompts.
- **Fallback notice:** `mm rank N: prefill MoE sub-group width up to W (workspace X GiB)` when enabled; spans that do not qualify run one call per chunk silently (same bits).
- **Exactness evidence:** Device test `test_prefill_group` (group call vs one call per chunk, 7 chunk layouts, bitwise); 8K and 32K pair runs: identical state / final-rows / result hashes in every arm, ranks agree.
- **Off switch:** STRIX_MM_PF_MOE_GROUP=1
- **Measured gain:** Kernel (whole MoE call, real weights and routes repeated per chunk): 2 chunks -4..-9 %, 4 chunks -13 %. MiniMax M3.1 FAST_I4 TTFT, TP2 USB4: 32K group 8 with calls of 4 chunks vs the default group 4, both orders: 49.20 -> 48.99 s, 49.25 -> 48.75 s (-0.4 %, -1.0 %); 32K group 4 with calls of 2 chunks: neutral (49.35 / 49.28 -> 49.36 / 49.15 s); 8K with one call for both chunks: +13..23 % (12.28 / 12.96 -> 15.14 / 14.60 s), which is why the automatic width keeps one call per chunk there.

<a id="mm-gu4"></a>

### Scalar gu4 expert addressing

**Engine:** `minimax`. **Control:** `STRIX_MINIMAX_GU4_SCALAR`. **Default:** ON (build time).

Use the scalar gu4 MoE expert-address reader.

- **Preconditions:** MiniMax build and supported expert layout.
- **Automatic selection:** CMake defaults the scalar reader on; the effective config reports its build state.
- **Fallback notice:** Build-time selection has no runtime fallback notice; use the previous reader by rebuilding.
- **Exactness evidence:** Same-layout expert reader qualification; verify model tokens/digests after changing the build.
- **Off switch:** STRIX_MINIMAX_GU4_SCALAR=OFF at CMake configure time
- **Measured gain:** No isolated measurement

<a id="minimax-grouped-prefill-async"></a>

### Grouped prefill early destination and late source fence

**Engine:** `minimax`. **Control:** `STRIX_MM_PF_ASYNC_START`, `STRIX_MM_PF_LATE_SRC_FENCE`, `STRIX_MM_PF_ASYNC_MIN_ROWS`. **Default:** ON for grouped calls whose every member has at least 2048 rows.

A grouped prefill call publishes its receive destination early and fences each member's source only before the next
producer overwrites it, so the copies overlap compute. Compute and scratch stay serialized; only copy timing changes.

- **Preconditions:** Two-rank grouped prefill; every member of the grouped call has at least `STRIX_MM_PF_ASYNC_MIN_ROWS` rows (default 2048; `0` removes the gate). Smaller groups take the ordinary path with byte-identical scheduling. The decision uses only the ordered member row counts and is identical on both ranks.
- **Exactness evidence:** Scheduling only: unchanged producer/post kernels, group rows, payload bytes, rank summation order, sequence/tags and chunk CRC. Complete token IDs identical in every measured arm, including resume, nested-512, nested-511 and a 7936-token grouped prompt on the async path (both ranks).
- **Off switch:** `STRIX_MM_PF_ASYNC_START=0` (global); `STRIX_MM_PF_LATE_SRC_FENCE=0` for the late fence; `STRIX_MM_BASELINE=1` unless explicitly overridden.
- **Measured gain:** Balanced 7940-token prefill (4096+3844): -2.3 to -2.6 % in both measurement orders. Unbalanced shapes (4096+443) measured neutral and take the ordinary path through the row gate.
- **Implementation / evidence:** [grouped prefill](minimax-grouped-prefill.md)

<a id="minimax-fast-i4-chain"></a>

### FAST_I4 INT4 MoE chain per chunk

**Engine:** `minimax`. **Control:** `STRIX_MOE_I4_CHAIN`, `STRIX_MOE_I4_CHAIN_GSAVE`. **Default:** ON with draft FAST_I4 (`STRIX_MMX_MODEL_FORMAT=fast_i4`) scope `all`.

The INT4 MoE prefill quantises the gate/up input once, runs gate/up as one paired grouped GEMM whose epilogue applies
SwiGLU and the down input transform, then the down GEMM and the ordered combine. It runs once per 4096-row pipeline
chunk, so chunk c's MoE overlaps the TP2 exchange of chunk c-1.

- **Preconditions:** Draft FAST_I4 (`STRIX_MMX_MODEL_FORMAT=fast_i4`) with `STRIX_MMX_FAST_I4_SCOPE=all`; FAST_I4 itself is a lossy opt-in identity whose quality gates are pending.
- **Exactness evidence:** Same bits as the unfused INT4 calls. 8K and 32K state, final-row and token anchors equal; ranks agree in every run.
- **Off switch:** `STRIX_MOE_I4_CHAIN=0` (unfused calls, same bits)
- **Measured gain:** 8K prefill 12.12 s vs 12.34 s unfused and 12.76 s vs 12.98 s (-1.7 %, both orders). 32K 55.23 s vs 55.74 s unfused (-0.9 %, mean of six n9 pairs, three in each order: -0.6 % S-first, -1.2 % X-first; single runs vary ±3 %). Gate/up keeps the free plan choice via FP32 gate save to global scratch (`STRIX_MOE_I4_CHAIN_GSAVE`, default on); the register save forced plan 1 (BM64) and cost +1.2 % at 32K. Chain GEMMs reach 31 % (8K) / 32 % (32K) of the iu4 WMMA peak.
- **Plan policy:** one host decision for every engine (`moe_i4::chain_plan` / `launch_chain` in [moe_i4_chain.hpp](../src/core/moe_i4_chain.hpp), policy in [moe_i4_chain_plan.hpp](../src/core/moe_i4_chain_plan.hpp)): the down runs the call's plan; gate/up shares it when the engine lends gate scratch, else it stays on 64-row tiles with its own tile list. MiniMax lends the scratch by default; GLM lends it only with `STRIX_GLM_I4_CHAIN_GSAVE=1` (its register form is faster, see [toggles](toggles.md)).
- **Implementation / evidence:** [draft FAST_I4](minimax-grouped-prefill.md#draft-fast_i4)

## GLM

<a id="glm-pf-seqpar"></a>
### Prefill sequence parallel ownership (`STRIX_GLM_PF_SEQPAR`)

Default `auto` requires ordinary TP2 replicated attention ownership, an internal communicator,
a pipeline-capable (GEMV Tier B) prefill path and `max_rows >= 2`. Auto declines to the legacy path
with `seqpar auto declined: <reason>` when ineligible; explicit `1` may refuse instead. Both ranks
vote on the installed decision before execution. OFF: `STRIX_GLM_PF_SEQPAR=0`; baseline sets `0`.
This changes row ownership only; no new mathematical identity or performance claim is introduced here.

<a id="glm-pf-aux-combine"></a>
### Prefill auxiliary combine (`STRIX_GLM_PF_AUX_COMBINE`)

Default `1` combines the auxiliary contribution in the exact MoE epilogue. The guard requires that
epilogue; other routes retain their existing combine. There is no separate fallback notice for this
local guard; effective config reports the selector. OFF: `STRIX_GLM_PF_AUX_COMBINE=0` restores the
separate combine; baseline sets `0`. No new timing qualification is claimed here.

<a id="glm-pf-in-token"></a>
### Prefill token-ordered MoE input transform (`STRIX_GLM_PF_IN_TOKEN`)

Default `1` runs the grouped MoE gate/up input transform (suh sign scale + Hadamard-128 to FP16 operand rows) in
token order: one CTA per (row, 1024-channel chunk) loads each x value once and writes the same FP16 rows for the
row's eight routed experts x two matrices and the shared expert. The tile-ordered kernel reads the row once per
(pair, matrix), 18 times, from an x buffer that is not cache resident at 8K. Device plan only (the host plan keeps
the tile-ordered kernel); rows the device plan rejects get only their shared-expert rows, as before. Same
operations in the same order, so the operand rows and every downstream output are bitwise equal (test:
`strix-hip-glm5-pf-exact-moe-tests`, device-plan arm). OFF: `STRIX_GLM_PF_IN_TOKEN=0` restores the tile-ordered
kernel; baseline sets `0`. The switch accepts only `0` or `1`.
The same switch covers the `fast_i4` routed layers (`glm_pf_iu4.inc`, `launch_i4_input`): their pre-pass writes the
routed rows as the gate/up A4 image (`I4TokenQuantSchedule`, the tile-ordered kernel's quantiser and rows) and the
shared rows as FP16. Before, those layers always took the tile-ordered kernel (rocprofv3, 32.5K FAST_I4 TP2:
`I4ReferenceSchedule` 1,570 ms over 136 calls, 11.5 ms per 4096-row call, versus the FP16 token-ordered form at
3.8 ms per call on the EXL3 layers). Row-set equality, drop rule and destination kind: `strix-glm-pf-input-rows-host-tests`.
- **Measured gain (TP2, GLM-5.3-Flash EXL3 4.05 bpw, one binary, unprofiled):** FAST identity 8K warm prefill ABAB,
  4 pairs in both orders: 10.55 -> 10.21 s (pair deltas -0.32, -0.31, -0.20 s and one -1.46 s outlier pair; median
  -0.31 s). Exact identity 8K: 13.195 -> 12.868 s with identical full logits files on both ranks. FAST 32K:
  43.49 -> 42.39 s (one pair). Exact identity 32K: 56.32 -> 53.41 s and 57.63 -> 55.52 s in two pairs (off first, on first): -2.9 / -2.1 s, mean -2.5 s (-4.5 %), identical full logits files on both ranks (an earlier single pair showed -5.5 s from a slow off arm; it did not reproduce).
  Logits and state digests identical to the off arm in every run, and the default build reproduces the 8K exact
  and FAST anchors of the previous default on both ranks.

<a id="glm-pf-scratch"></a>
### Prefill scratch capacity (`STRIX_GLM_PF_SCRATCH`)

Default `auto` tries the original full arena, then routed scratch under the joint rank capacity
admission guard. Candidate/refusal and selected-layout notices report the layout and reason;
exhausted permitted candidates refuse startup. OFF: `STRIX_GLM_PF_SCRATCH=full` pins the original
arena and disables automatic routed fallback; baseline sets `full`. Explicit `routed` pins routed scratch.
This is a storage organization choice, with no kernel arithmetic change.

<a id="glm-pf-attn-qwin"></a>
### Prefill attention query window (`STRIX_GLM_PF_ATTN_QWIN`)

Default `auto` tries full-query-chunk candidates before a 2048-row query window, guarded by joint
rank capacity admission. Candidate/refusal and selected-layout notices report the admitted window
and reason; exhausted permitted candidates refuse startup. OFF: `STRIX_GLM_PF_ATTN_QWIN=0` pins
the original full query chunk; baseline sets `0`. Explicit windows pin that capacity policy.
Only query staging is windowed; attention mathematics remain unchanged.

Inspection reports the resolved seqpar decision and the initial capacity candidate with its
`capacity_layout_reason`. `--print-effective-config` exits before device/peer work, so channel and
capacity admission remain explicitly pending. Execution reports the admitted `capacity_layout()`
and `capacity_layout_reason()` after the rank vote. Apply these startup controls consistently on
both ranks and restart for A/B comparisons; explicit environment overrides still win over baseline.

### KV cache sharding and shared transport progress

GLM token sharding is a qualified FAST memory profile for one request on a two-node pair. It
stores each node's own token blocks, preserves global top-k selection through exchanged score
keys, and merges the FP32 attention partials in fixed rank order. Because this changes summation
order, its declared numerical identity differs from the default bitwise exact replicated profile.
Sharding is off by default (`STRIX_GLM_KV_SHARD` unset = `0`). With `STRIX_GLM_KV_SHARD=auto` startup selects sharding only when replicated-state
admission fails and sharded admission succeeds. `=1` forces sharding; `=0` forces replication.
Only `--profile fast` or `turbo` admit the sharded (FAST) layout: under EXACT, QUALITY or `--baseline`, `=1` is
refused and `auto` chooses among the replicated layouts only.
The current scope requires `STRIX_GLM_PF_PIPELINE=1`, one request, chunked prefill and no MTP
or speculation. See the [KV storage and GLM token sharding guide](engine/kv-sharding.md) for
engine layout comparisons, measured capacity and timing, startup verification and limits.

`STRIX_XPORT_SMALL_SPIN=1` independently opts into shared small-message progress for TP2
engines. USB4 full-duplex exchanges up to 256 KiB including trailers use caller-thread eager
progress, with a fixed 100 microsecond spin budget before ordinary polling. `STRIX_DIST_USB4_EAGER=0`
still disables eager dispatch; one-way and larger exchanges retain their route. Worker mailbox
polling amortizes clock reads over at most 64 pauses, caps idle spin at 3 ms, and retains the
existing sleep handshake, deadlines, cancellation, CRC and receive-lifetime fences. Existing
unbounded `STRIX_DIST_USB4_SPIN=1` is a separate control; leave it off when measuring this budget.
Unset or `STRIX_XPORT_SMALL_SPIN=0` restores the previous progress policy after restart.
This scheduling draft has host checks; native compiler, bitwise decode and complete-workload
timing gates remain pending for GLM and DeepSeek. No speed gain is qualified.

`STRIX_XPORT_SMALL_SPIN=1` independently opts into shared small-message progress for TP2
engines. USB4 full-duplex exchanges up to 256 KiB including trailers use caller-thread eager
progress, with a fixed 100 microsecond spin budget before ordinary polling. `STRIX_DIST_USB4_EAGER=0`
still disables eager dispatch; one-way and larger exchanges retain their route. Worker mailbox
polling amortizes clock reads over at most 64 pauses, caps idle spin at 3 ms, and retains the
existing sleep handshake, deadlines, cancellation, CRC and receive-lifetime fences. Existing
unbounded `STRIX_DIST_USB4_SPIN=1` is a separate control; leave it off when measuring this budget.
Unset or `STRIX_XPORT_SMALL_SPIN=0` restores the previous progress policy after restart.
This scheduling draft has host checks; native compiler, bitwise decode and complete-workload
timing gates remain pending for GLM and DeepSeek. No speed gain is qualified.

```sh
strix-glm5-rank MODEL_DIR --world 2 --rank R --transport usb4-auto --prompt PROMPT.u32 --decode 64
```

Launch both ranks with the same model, prompt and compatible transport. `--print-effective-config` reports
the resolution before GPU/peer work. Defaults: `--identity r1b`, `--mtp 0`, `--prefill auto`,
`--decode-xch xfer`. R1b uses R1 prompt arithmetic and R1b generation; `--identity r1` restores R1 throughout.
`STRIX_GLM_IDENTITY` overrides the CLI identity; CLI prefill overrides `STRIX_GLM_PREFILL`;
`STRIX_GLM_DECODE_XCH` overrides CLI exchange. Explicit values win over baseline defaults.

R1b changes FP32 summation order and is **not bit-identical to R1**. Own-identity runs are stable, but the
32-prompt/8192-position comparison found 99.19% top-1 agreement and mean KL about 1.8e-3 nats; free runs
diverged on 28/32 prompts within 19-227 tokens. Measured R1b 41.93-41.96 versus R1 47.33-47.48 ms/token
is an identity comparison, not an exact R1 optimization. The faster R1b kernels separately measured R1/R8
-7.8/-5.4% with the same tokens within R1b. See [identity implementation](../src/glm/engine/glm_r1b.hip).

`--baseline` / `STRIX_GLM_BASELINE=1` restores R1, reference prefill, MTP loaded, comm decode exchange and
the listed off values unless explicitly overridden. `STRIX_GLM_MOE=fast` remains on: prepared reference
experts do not fit the real TP2 rank's GTT. Its per-item `ref` switch is not a runnable full-model baseline.
Use G3/G4, `--idcheck`, prefill logits/digests and the speculative oracle within the selected identity;
R1b-vs-R1 agreement is reported separately from those exactness gates.

<a id="glm-prefill"></a>

### Exact chunked prefill

**Engine:** `glm`. **Control:** `--prefill auto`. **Default:** auto.

Use chunked gemv prefill with the R1 arithmetic identity.

- **Preconditions:** Ordinary prefill, MTP/spec off, not r1b-all, G3-only/smoke/memory-plan/identity-check/reference-gate modes, with capacity for chunked path/workspace.
- **Automatic selection:** auto chooses gemv for normal generation; excluded diagnostic/spec modes choose ref. R1b default still prefills in R1.
- **Fallback notice:** At world 1, failed auto admission prints `prefill auto: exact chunked path not admitted (...) -> ref (same bits, slower)`. Explicit requests and world 2 failures propagate so peers cannot choose incompatible exchange patterns.
- **Exactness evidence:** Real-model logits are bitwise equal on both ranks to previous exact R1 prefill; 1K/8K/32K gates. This does not assert R1b decode equality to R1.
- **Off switch:** --prefill ref; STRIX_GLM_PREFILL=ref if no CLI prefill override
- **Measured gain:** 1K/8K/32K TTFT 4.268/34.70/144.75 s = 240/236/226 tok/s
- **Implementation / evidence:** [Resolver](../src/glm/load/glm_rank_defaults.hpp), [admission](../apps/glm_rank_main.cpp)

<a id="glm-identity"></a>

### R1b decode identity

**Engine:** `glm`. **Control:** `--identity r1b`. **Default:** ON.

Use R1 prompt arithmetic and the R1b generation identity.

- **Preconditions:** Admitted GLM model, R1b kernels and identity-specific reference.
- **Automatic selection:** Default identity is r1b unless CLI/environment chooses another; baseline uses r1.
- **Fallback notice:** No automatic substitution between identities; explicit unsupported settings retain validation.
- **Exactness evidence:** Stable within R1b; not bit-identical to R1. Teacher-forced top-1 agreement 8126/8192; mean KL ~1.8e-3 nats; free runs diverge on 28/32 prompts.
- **Off switch:** --identity r1 (unset STRIX_GLM_IDENTITY, which otherwise wins)
- **Measured gain:** 41.93-41.96 vs R1 47.33-47.48 ms/token (-11.5%)

<a id="glm-xfer"></a>

### Direct decode exchange

**Engine:** `glm`. **Control:** `--decode-xch xfer`. **Default:** ON.

Use the production Xfer decode exchange.

- **Preconditions:** Two-rank transport, compatible exchange buffers and topology.
- **Automatic selection:** Default xfer; baseline comm; STRIX_GLM_DECODE_XCH overrides CLI.
- **Fallback notice:** Invalid/incompatible transport fails; no independent per-rank protocol fallback.
- **Exactness evidence:** Same-identity rank token/state/logit gates and exchange integrity checks.
- **Off switch:** --decode-xch comm (unset overriding environment)
- **Measured gain:** Boundary bundle reduces exchange overhead; no isolated measurement

<a id="glm-kda-tree"></a>

### KDA two-barrier-tree column-quad forms

**Engine:** `glm`. **Control:** `STRIX_GLM_KDA_TREE; STRIX_GLM_KDA_LANES`. **Default:** on.

The automatic KDA lane form uses the two-barrier-tree column-quad kernels: 2ct at one row, cqst at 2..8 rows (same bits as 2c / cqs).

- **Preconditions:** Decode KDA steps of 1..8 independent rows; kSeq keeps 2 lanes.
- **Automatic selection:** Automatic unless STRIX_GLM_KDA_LANES names a form.
- **Fallback notice:** None; STRIX_GLM_KDA_TREE=0 restores 2c / cqs.
- **Exactness evidence:** KDA kernel gate 57/0 bitwise (2ct / cqst vs 2c / cqs); real GLM-5.3-Flash TP2 on the pair, default (2ct / cqst) and STRIX_GLM_KDA_TREE=0 arms alternating: R1b decode 64 tokens fnv 8256e1e0 on both ranks and R8 batch fnv 99838248 in every arm, spec SP1a PASS on both ranks.
- **Off switch:** STRIX_GLM_KDA_TREE=0
- **Measured gain:** kda.step us 2c -> 2ct / cqs -> cqst: R1 34.4 -> 33.9, R2 63.3 -> 62.8, R4 111.1 -> 109.1, R8 209.1 -> 208.0 (-0.5..-1.8 %); model decode A/B (fresh processes A B B A A B): R1 40.12 vs 40.13 ms/token, R8 112.85 vs 112.95 ms/step (not slower)

<a id="glm-hp-crc-parallel"></a>

### Parallel host CRC

**Engine:** `glm`. **Control:** `STRIX_DIST_CRC_PARALLEL`. **Default:** 1.

Compute host transport CRC using parallel workers while retaining integrity checks.

- **Preconditions:** Host-path exchange; compatible rank protocol.
- **Automatic selection:** Unset resolves to 1; the app exports it before runtime readers. Explicit values win.
- **Fallback notice:** Outside supported geometry, keep the supported exact dispatch; invalid explicit combinations fail. No general per-item decline line.
- **Exactness evidence:** Measurement: hp host path, exact TTFT 1K -8.5 %, 8K -3.1 %, logits fnv matches reference 16/16; compare complete same-identity tokens plus logits/state digests. R1b items are not a claim of R1 equality.
- **Off switch:** STRIX_DIST_CRC_PARALLEL=0
- **Measured gain:** hp host path, exact TTFT 1K -8.5 %, 8K -3.1 %, logits fnv matches reference 16/16
- **Implementation / evidence:** [29-item resolver](../src/glm/load/glm_rank_defaults.hpp)

<a id="glm-hp-crc-overlap"></a>

### Host CRC overlap

**Engine:** `glm`. **Control:** `STRIX_DIST_HOST_CRC_OVERLAP`. **Default:** 1.

Overlap host CRC work with exchange transfers.

- **Preconditions:** Host-path exchange with integrity checks enabled.
- **Automatic selection:** Unset resolves to 1; the app exports it before runtime readers. Explicit values win.
- **Fallback notice:** Outside supported geometry, keep the supported exact dispatch; invalid explicit combinations fail. No general per-item decline line.
- **Exactness evidence:** Measurement: hp host path, exact TTFT 1K -8.5 %, 8K -3.1 %, logits fnv matches reference 16/16; compare complete same-identity tokens plus logits/state digests. R1b items are not a claim of R1 equality.
- **Off switch:** STRIX_DIST_HOST_CRC_OVERLAP=0
- **Measured gain:** hp host path, exact TTFT 1K -8.5 %, 8K -3.1 %, logits fnv matches reference 16/16
- **Implementation / evidence:** [29-item resolver](../src/glm/load/glm_rank_defaults.hpp)

<a id="glm-hp-chunk-bytes"></a>

### Host transfer chunks

**Engine:** `glm`. **Control:** `STRIX_DIST_HOST_CHUNK_BYTES`. **Default:** 1048576.

Split host exchange payloads into 1 MiB chunks.

- **Preconditions:** Host-path exchange and chunk support.
- **Automatic selection:** Unset resolves to 1048576; the app exports it before runtime readers. Explicit values win.
- **Fallback notice:** Outside supported geometry, keep the supported exact dispatch; invalid explicit combinations fail. No general per-item decline line.
- **Exactness evidence:** Measurement: hp host path, exact TTFT 1K -8.5 %, 8K -3.1 %, logits fnv matches reference 16/16; compare complete same-identity tokens plus logits/state digests. R1b items are not a claim of R1 equality.
- **Off switch:** STRIX_DIST_HOST_CHUNK_BYTES=0
- **Measured gain:** hp host path, exact TTFT 1K -8.5 %, 8K -3.1 %, logits fnv matches reference 16/16
- **Implementation / evidence:** [29-item resolver](../src/glm/load/glm_rank_defaults.hpp)

<a id="glm-hsa-no-fragment-allocator"></a>

### Allocator granules

**Engine:** `glm`. **Control:** `HSA_DISABLE_FRAGMENT_ALLOCATOR`. **Default:** 1.

Disable the HSA fragment allocator so production allocation granules fit GTT.

- **Preconditions:** Runtime allocator and GTT capacity for the production model.
- **Automatic selection:** Unset resolves to 1; the app exports it before runtime readers. Explicit values win.
- **Fallback notice:** Outside supported geometry, keep the supported exact dispatch; invalid explicit combinations fail. No general per-item decline line.
- **Exactness evidence:** Measurement: production decode and prefill configuration; allocator granules fit GTT; compare complete same-identity tokens plus logits/state digests. R1b items are not a claim of R1 equality.
- **Off switch:** HSA_DISABLE_FRAGMENT_ALLOCATOR=0
- **Measured gain:** production decode and prefill configuration; allocator granules fit GTT
- **Implementation / evidence:** [29-item resolver](../src/glm/load/glm_rank_defaults.hpp)

<a id="glm-r1b-dense-auto"></a>

### R1b dense scheduling

**Engine:** `glm`. **Control:** `STRIX_GLM_R1B_DENSE`. **Default:** 7.

Select dense variant 7 within the R1b generation identity.

- **Preconditions:** R1b generation identity and supported dense sites.
- **Automatic selection:** Unset resolves to 7; the engine default provides it; the resolver reports it. Explicit values win.
- **Fallback notice:** Outside supported geometry, keep the supported exact dispatch; invalid explicit combinations fail. No general per-item decline line.
- **Exactness evidence:** Measurement: R1b-fast kernels -7.8 % R1 / -5.4 % R8, same tokens; compare complete same-identity tokens plus logits/state digests. R1b items are not a claim of R1 equality.
- **Off switch:** STRIX_GLM_R1B_DENSE=2
- **Measured gain:** R1b-fast kernels -7.8 % R1 / -5.4 % R8, same tokens
- **Implementation / evidence:** [29-item resolver](../src/glm/load/glm_rank_defaults.hpp)

<a id="glm-r1b-hc-v4"></a>

### R1b HC v4

**Engine:** `glm`. **Control:** `STRIX_GLM_R1B_HC`. **Default:** 4.

Use HC variant 4 within the R1b generation identity.

- **Preconditions:** R1b generation identity and compatible HC sites.
- **Automatic selection:** Unset resolves to 4; the engine default provides it; the resolver reports it. Explicit values win.
- **Fallback notice:** Outside supported geometry, keep the supported exact dispatch; invalid explicit combinations fail. No general per-item decline line.
- **Exactness evidence:** Measurement: with r1b-dense-auto, R1b-fast kernels -7.8 % R1 / -5.4 % R8, same tokens; compare complete same-identity tokens plus logits/state digests. R1b items are not a claim of R1 equality.
- **Off switch:** STRIX_GLM_R1B_HC=1
- **Measured gain:** with r1b-dense-auto, R1b-fast kernels -7.8 % R1 / -5.4 % R8, same tokens
- **Implementation / evidence:** [29-item resolver](../src/glm/load/glm_rank_defaults.hpp)

<a id="glm-hc-pre-v7"></a>

### HC pre v7

**Engine:** `glm`. **Control:** `STRIX_GLM_HC_PRE_V`. **Default:** 7.

Use the qualified v7 pre-HC reduction/normalization schedule.

- **Preconditions:** Supported HC pre shapes and norm/weight geometry.
- **Automatic selection:** Unset resolves to 7; the engine default provides it; the resolver reports it. Explicit values win.
- **Fallback notice:** Outside supported geometry, keep the supported exact dispatch; invalid explicit combinations fail. No general per-item decline line.
- **Exactness evidence:** Measurement: hc_pre 77.4-77.9 vs 102.1-102.8 us, gates 0-7 bitwise; tokens match reference; compare complete same-identity tokens plus logits/state digests. R1b items are not a claim of R1 equality.
- **Off switch:** STRIX_GLM_HC_PRE_V=4
- **Measured gain:** hc_pre 77.4-77.9 vs 102.1-102.8 us, gates 0-7 bitwise; tokens match reference
- **Implementation / evidence:** [29-item resolver](../src/glm/load/glm_rank_defaults.hpp)

<a id="glm-post-exchange-fast"></a>

### Fast post-exchange consumers

**Engine:** `glm`. **Control:** `STRIX_GLM_POST`. **Default:** fast.

Consume post-exchange values through fused fast kernels rather than separate reference consumers.

- **Preconditions:** Compatible two-rank post-exchange buffers.
- **Automatic selection:** Unset resolves to fast; the engine default provides it; the resolver reports it. Explicit values win.
- **Fallback notice:** Outside supported geometry, keep the supported exact dispatch; invalid explicit combinations fail. No general per-item decline line.
- **Exactness evidence:** Measurement: fast post-exchange consumers match STRIX_GLM_POST=ref and reference (real model, 6 layers); compare complete same-identity tokens plus logits/state digests. R1b items are not a claim of R1 equality.
- **Off switch:** STRIX_GLM_POST=ref
- **Measured gain:** fast post-exchange consumers match STRIX_GLM_POST=ref and reference (real model, 6 layers)
- **Implementation / evidence:** [29-item resolver](../src/glm/load/glm_rank_defaults.hpp)

<a id="glm-attn-fast"></a>

### Fast attention

**Engine:** `glm`. **Control:** `STRIX_GLM_ATTN`. **Default:** fast.

Install FastAttn at the attention seam, preserving the selected identity and state contract.

- **Preconditions:** Supported attention geometry; reference form supports plain execution only.
- **Automatic selection:** Unset resolves to fast; the engine default provides it; the resolver reports it. Explicit values win.
- **Fallback notice:** Explicit ref is for plain execution only; speculative verify on the reference seam fails validation.
- **Exactness evidence:** Measurement: FastAttn matches STRIX_GLM_ATTN=ref (G3), Tier A 12-40x; compare complete same-identity tokens plus logits/state digests. R1b items are not a claim of R1 equality.
- **Off switch:** STRIX_GLM_ATTN=ref
- **Measured gain:** FastAttn matches STRIX_GLM_ATTN=ref (G3), Tier A 12-40x
- **Implementation / evidence:** [29-item resolver](../src/glm/load/glm_rank_defaults.hpp)

<a id="glm-attn-tierb-fused"></a>

### Fused attention Tier B

**Engine:** `glm`. **Control:** `STRIX_GLM_TIERB`. **Default:** fused.

Use fused Tier-B attention projections from raw weights instead of prepared library linears.

- **Preconditions:** TP2 attention, supported projection shapes and raw weights.
- **Automatic selection:** Unset resolves to fused; the engine default provides it; the resolver reports it. Explicit values win.
- **Fallback notice:** Outside supported geometry, keep the supported exact dispatch; invalid explicit combinations fail. No general per-item decline line.
- **Exactness evidence:** Measurement: fused Tier B -2.46 ms/token vs strix_gemv, tokens match reference; compare complete same-identity tokens plus logits/state digests. R1b items are not a claim of R1 equality.
- **Off switch:** STRIX_GLM_TIERB=lib
- **Measured gain:** fused Tier B -2.46 ms/token vs strix_gemv, tokens match reference
- **Implementation / evidence:** [29-item resolver](../src/glm/load/glm_rank_defaults.hpp)

<a id="glm-xfer-boundary-fused"></a>

### Fused Xfer boundary

**Engine:** `glm`. **Control:** `STRIX_GLM_BOUNDARY`. **Default:** 1.

Fuse exchange reduction and its dependent boundary work.

- **Preconditions:** Compatible Xfer decode boundary.
- **Automatic selection:** Unset resolves to 1; the engine default provides it; the resolver reports it. Explicit values win.
- **Fallback notice:** Outside supported geometry, keep the supported exact dispatch; invalid explicit combinations fail. No general per-item decline line.
- **Exactness evidence:** Measurement: Xfer reduce +1.41 -> fused boundary ~+1.10 ms/token over local, bitwise; compare complete same-identity tokens plus logits/state digests. R1b items are not a claim of R1 equality.
- **Off switch:** STRIX_GLM_BOUNDARY=0
- **Measured gain:** Xfer reduce +1.41 -> fused boundary ~+1.10 ms/token over local, bitwise
- **Implementation / evidence:** [29-item resolver](../src/glm/load/glm_rank_defaults.hpp)

<a id="glm-xfer-producer-publish"></a>

### Producer exchange publish (GLM decode)

**Engine:** `glm`. **Control:** `STRIX_GLM_XB_PUBLISH`. **Default:** 1.

The kernel that stores the last bytes of a rank's exchanged partial (the attention output projection and the MoE down kernel) writes it straight into the exchange TX slot and raises the TX flag itself, through the shared helper `include/strix/pair/producer_publish.hpp`. The copy-and-publish launch between the producer and the post-exchange kernel is gone, and the latency-bound exchange starts at the end of the producer instead of one launch later (about 8 us per exchange in a kernel trace, 90 exchanges per token).

- **Preconditions:** Pair decode and speculative verify rows on the Xfer exchange with the fused boundary (`STRIX_GLM_BOUNDARY`), fast attention and fast MoE seams. Dense FFN layers and prefill keep the copy.
- **Automatic selection:** Unset resolves to 1. Seams that do not publish, or exchanges without a producer slot, keep the copy path.
- **Fallback notice:** None; an output projection that does not write the whole partial in one launch is followed by one publish launch.
- **Exactness evidence:** In-process A B A over the switch, 1K prompt: tokens, last logits and state digests identical in every run; fresh-process arms at 8K (plain and speculative): identical token digests.
- **Off switch:** STRIX_GLM_XB_PUBLISH=0
- **Measured gain:** GLM-5.3 TP2 USB4 plain decode, 1K, in-process A B A: 39.06 / 39.05 -> 38.42 ms/token (-1.6 %); MoE producer alone 39.05 / 39.04 -> 38.74 (-0.8 %). Fresh processes at 8K: plain 40.01 / 39.75 -> 39.33 ms/token (-1.4 %), speculative default 23.05 / 23.51 -> 22.84 ms/token (-1.9 %).
- **Implementation / evidence:** [shared helper](../include/strix/pair/producer_publish.hpp), [exchange slot](../src/glm/xfer/glm_xfer_exchange.hpp)

<a id="glm-moe-fast"></a>

### Fast raw-expert MoE

**Engine:** `glm`. **Control:** `STRIX_GLM_MOE`. **Default:** fast.

Use raw-only expert storage and the bitwise FastMoe implementation so the TP2 model fits GTT.

- **Preconditions:** Real TP2 raw expert slices; prepared reference experts exceed GTT.
- **Automatic selection:** Unset resolves to fast; the engine default provides it; the resolver reports it. Explicit values win.
- **Fallback notice:** Baseline retains fast MoE; explicit ref may fail full-model TP2 memory admission. No silent numerical-identity substitution.
- **Exactness evidence:** Measurement: FastMoe matches DefaultMoe bitwise (real TP2 slices); raw-only experts (fits GTT); compare complete same-identity tokens plus logits/state digests. R1b items are not a claim of R1 equality.
- **Off switch:** STRIX_GLM_MOE=ref (excluded from master baseline for capacity)
- **Measured gain:** FastMoe matches DefaultMoe bitwise (real TP2 slices); raw-only experts (fits GTT)
- **Implementation / evidence:** [29-item resolver](../src/glm/load/glm_rank_defaults.hpp)

<a id="glm-max-rows-auto"></a>
### Memory-admitted prefill chunk rows

**Engine:** `glm`. **Control:** `--max-rows`, `STRIX_GLM_MAX_ROWS_AUTO`. **Default:** automatic 8192 or 4096.

- **Routes:** The 8192 default, when both ranks admit it, applies to prompt prefill in two-rank decode
  runs: production decode with MTP self-speculation and plain chunked prefill inside `--decode` runs.
  `--pf-ttft` and gate harnesses keep 4096 unless `--max-rows 8192` is given explicitly.
  Reference prefill (`--prefill ref`, automatic prefill under `r1b-all` or `--idcheck` with decode)
  uses fixed 4096 with source `auto-4096-ref`, without auto admission or a row-count agreement exchange.
- **Automatic selection:** After load planning and allocator calibration, before weight and row-buffer allocation,
  the app checks the same physical load, first-forward reserve, pinned staging, whole-tensor read and bounce
  terms as load admission. Headroom subtracts free CMA and file pages in CMA; the GTT limit and its margin
  also apply. Prefill path, workspace, install owners and communication growth are included, along with the
  device-free guard. RAM headroom retains the largest of 8 GiB, the load margin and the prefill margin.
  Missing telemetry or a refused 8192 candidate selects 4096 before rank agreement.
- **Rank agreement:** Normal two-rank Comm decode reuses the existing eligibility exchange and mismatch vote.
  A spare configuration bit carries auto mode; only auto row values are negated so the merge selects the
  minimum proposed count. Both auto ranks use 8192 only if both admit it. Mixed auto/fixed modes refuse on
  both ranks before any forward. Fixed modes preserve the existing payload bytes, message count and tags. After communication growth,
  a fresh admission check uses one auto-only minimum vote; a refusal at 8192 selects 4096 on both ranks.
- **Protocol limitation:** Prefill-only, reference gates and batch-only runs have no common startup configuration
  exchange. Two-rank Comm auto uses 4096 with source `auto-4096-no-handshake`, resolved independently
  from local flags before engine construction, without a control exchange. Explicit `--max-rows` must match on both ranks.
  Fixed-mode row mismatches in these runs cannot be checked at startup without changing their wire protocol;
  only normal decode has the existing equality check. External `--xch xfer` auto resolves to 4096 with source
  `auto-4096-xfer` and performs no row-count or host configuration exchange.
- **Communication memory:** Auto constructs the Communicator and CommExchange with 4096-row capacity and grows
  them only after agreement on 8192. A 4096 fallback shrinks both pools to exactly the off-switch communication capacity.
- **Preconditions:** Omitted `--max-rows`, outside baseline, with `STRIX_GLM_MAX_ROWS_AUTO` unset or enabled.
  Explicit row counts retain their value; baseline retains 1024 unless explicitly overridden. Existing load and
  prefill allocation guards still apply, including protection against memory pressure changing during load.
- **Inspection:** `--print-effective-config` reports the host-independent candidate and startup policy,
  without host measurements. Startup stderr logs admission headroom and the final `max-rows` value and source:
  `auto-8192`, `auto-4096-memory`, `auto-4096-no-handshake`, `auto-4096-ref`, `auto-4096-xfer`, `explicit` or `baseline`.
- **Exactness evidence:** Measured 8,192-row chunks produce the same logits and tokens as 4096 on the exact
  prefill route; chunk size preserves its arithmetic.
- **Off switch:** `STRIX_GLM_MAX_ROWS_AUTO=0` restores fixed 4096; `--max-rows N` fixes an explicit size.
- **Measured gain:** Chunked-prefill route at 8192 rows: TTFT -4 % at 8K; 32K 116.3 to 109.9 s (-5.5 %);
  about 7.3 GiB additional GPU memory per node. Measuring this with `--pf-ttft` requires explicit `--max-rows 8192`.

<a id="glm-pf-exact-moe-auto"></a>
<a id="glm-pf-exact-moe-v3"></a>

### Exact prefill MoE auto

**Engine:** `glm`. **Control:** `STRIX_GLM_PF_EXACTMOE_V`. **Default:** auto.

Grouped expert work in exact chunked prefill; calls of 128 rows or more run routed and shared experts through the X3 core (v11: activations in scalar registers, LDS only for decoded weights; whole 64-row tiles at eight rows per wave and each group's remainder in 1/2/4-row-per-wave buckets), smaller calls keep the W2 grouped path (v3), whose tiles compute only the smallest row bucket (1/2/4/8/16) covering their rows. The expert plan (pairs, tiles, groups) is built on the GPU from the routed ids, so a MoE call needs no route download, host grouping or plan upload.

- **Preconditions:** Exact chunked prefill; auto takes v14 for MoE calls of at least 128 rows (STRIX_GLM_PF_EXACTMOE_X_MIN_ROWS) and v3 below. 14 is v11 with each group's remainder above 32 rows run as one padded 64-row tile (one weight decode instead of two 32-row passes); 11 the previous default, 10 the X3 core with 32/64-row tiles per group, 7 the previous X2 core, 3 forces v3 for every call; STRIX_GLM_PF_EXACTMOE_V3_RCAP=0 makes v3 compute 16 rows per tile again. The device plan needs a grouped variant (3, 6-11) and 16-row work tiles; STRIX_GLM_PF_EXACTMOE_PLAN=host keeps the host plan.
- **Automatic selection:** Unset resolves to auto; the app sets it; the resolver reports it in `--print-effective-config`. Explicit values win; `--baseline` sets 1.
- **Fallback notice:** Below the row threshold v3 runs; invalid values fail. No silent numerical-identity substitution.
- **Exactness evidence:** Bitwise for all outputs: v7, v10, v11 and v14 route routed and shared experts through the X2 / X3 cores with the v3 expert order, gather/scatter and fold (X3 keeps the X2 DOT2 chains, reduce4 and split order; only the operand source changes); v3 and v11 row buckets run the same statements for every live row; the device plan's pairs, tiles and groups are byte-equal to the host plan for every gated call, and invalid ids raise the engine's flag instead of throwing; MoE outputs, FP16 down inputs and final rows equal v3 for row tails, 2047/2048/2049 and 4096-row calls, concentrated expert groups, signed zero, FP16 subnormals, +-Inf and NaN payloads; on the real pair decode anchors, speculative oracle and 1K/8K/32K prefill logits equal the v3 path. Internal FP32 gate/up workspace NaN payloads may differ in the FP16 overflow case (+Inf meeting -Inf inside a DOT2 chain; not reachable with finite activations); the payload is discarded at the FP16 down input.
- **Off switch:** STRIX_GLM_PF_EXACTMOE_V=11, 10, 7 (previous large-call cores) or 3; STRIX_GLM_PF_EXACTMOE_V3_RCAP=0; STRIX_GLM_PF_EXACTMOE_PLAN=host; 1 for the baseline
- **Measured gain:** 8K TTFT 25.24 -> 20.32 s (-19.5 %) and 1K 3.75 -> 3.18 s (-15 %) vs STRIX_GLM_PF_EXACTMOE_V=7 in the same run (two pairs each, 8,192-row chunks); MoE call v7 -> v11: 128 rows 17.2 -> 10.1 ms, 512 rows 29.2 -> 16.9 ms, 4096 rows 127 -> 75 ms; v3 row buckets -18 to -22 % on calls of 33-100 rows
- **Implementation / evidence:** [resolver](../src/glm/load/glm_rank_defaults.hpp), [MoE](../src/glm/prefill/glm_pf_exact_moe.hip), [tests](../tests/hip_glm_pf_exact_moe_tests.hip)

<a id="glm-pf-exact-x"></a>

### Exact prefill X3 linear core

**Engine:** `glm`. **Control:** `STRIX_GLM_PF_EXACT_X`. **Default:** auto.

Register-blocked exact prefill linear: LDS-decoded weights reused over 64 rows, activations read with scalar loads, four outputs x eight rows per lane (X3; X2 = LDS activations over 32 rows with next-stage register prefetch).

- **Preconditions:** Exact chunked prefill linears; auto takes the X3 core with eight rows per wave for calls of at least 64 rows (32 when the FAST WMMA identity is selected; STRIX_GLM_PF_EXACT_X_MIN_ROWS overrides, 2048 restores the former floor) and the TM16 path below. The floor is one host-only policy (glm_pf_dense_policy.hpp) shared by the launcher, the rank CLI and the server; the server resolves its decode-first prefill chunk (--prefill-chunk, default 512 tokens = two 256-row calls on the pair) with it, grows the default chunk up to 1024 tokens when that keeps the large-call core, and prints effective serve-prefill-chunk=... with the reason whenever chunked calls decline it. 1, 2, 3 or 4 force X, X2, X3 (four rows per wave) or X3 (eight) for every call.
- **Automatic selection:** Unset resolves to auto; the app sets it; the resolver reports it in `--print-effective-config`. Explicit values win; `--baseline` sets 0.
- **Fallback notice:** Below the row threshold the TM16 path runs; invalid values fail. No silent numerical-identity substitution.
- **Exactness evidence:** Bitwise: X/X2/X3 keep the TM path's DOT2 chains, fold and split order (X3 reads the wave-uniform activation pairs with scalar loads; LDS holds only decoded weights); dense outputs byte-equal TM for row tails 1..32, 2047/2048/2049 and 4096-row calls, signed zero, FP16 subnormals, +-Inf and NaN payloads; on the real pair decode anchors, speculative oracle and 1K/8K/32K prefill logits equal the X=0 path.
- **Off switch:** STRIX_GLM_PF_EXACT_X=2 (previous X2 core) or 0
- **Measured gain:** X3: 8K TTFT 21.42 -> 18.37 s (-14.3 %) vs STRIX_GLM_PF_EXACT_X=2 in the same run (two pairs, MoE v10 in both arms); X2 earlier: 8K 29.59 -> 27.93 s (-5.6 %) vs X=0; logits bitwise on both ranks. Row floor 2048 -> 64 (32 with FAST WMMA), pair, fresh process per arm: 1,024-token prompt exact 2.429 -> 2.055 s (-15.4 %), logits, state and tokens identical on both ranks; served 8,192-token prompt admitted while another request decodes, FAST profile: time to first token about 22.6 -> 18.56 s (362 -> 441 tok/s), every chunk call on the WMMA core (6,496 launches, none bypassed) and the same 16 tokens as the request served alone (before, the first token differed); background stream 2.03 -> 2.71 tok/s during the prefill, longest stall 1.64 -> 1.23 s. The 8K whole-prompt route is unchanged (8.93 s, same logits)
- **Implementation / evidence:** [resolver](../src/glm/load/glm_rank_defaults.hpp), [X core](../src/glm/prefill/glm_pf_exact_x.hpp), [tests](../tests/hip_glm_pf_exact_tests.hip)

<a id="glm-pf-obar-v5"></a>

### Prefill MLA o-bar v10

**Engine:** `glm`. **Control:** `STRIX_GLM_PF_OBAR`. **Default:** 10.

Exact MLA probability-weighted latent sum (o-bar) with the same lane chains and 256-lane pairing tree as v5, placed as
4 heads x 4 latent dims per thread: the probabilities are wave-uniform and come through scalar registers, and the latent
is widened to f32 once per block (v7). v10 keeps v7's k order and merge and stages the latent 2 k per batch in LDS
(18 KB, 4 CTAs per WGP).

- **Preconditions:** Exact chunked prefill, 32 MLA heads per rank (64 heads use v2).
- **Automatic selection:** Unset resolves to 10; the engine default provides it; the resolver reports it. Explicit values win.
- **Fallback notice:** 64 heads run v2 (same bits); invalid explicit combinations fail.
- **Exactness evidence:** Bitwise equal to v7, v5 and the decode kernel on the prefill gate (probabilities, o-bar, outputs; NaN/Inf/subnormal latents, list lengths 1..2051).
- **Off switch:** STRIX_GLM_PF_OBAR=7 (v7), =5 (v5) or =2 (v2)
- **Measured gain:** 9.0-10.2 vs 16.6-17.3 us/row per DSA layer at chunk positions 4096..28672 (6.6 vs 11.3 at 0); v5 was 2.9x v2
- **Implementation / evidence:** [29-item resolver](../src/glm/load/glm_rank_defaults.hpp)

<a id="glm-pf-mla-gemm-v2"></a>

### Prefill MLA absorb / output GEMM v2

**Engine:** `glm`. **Control:** `STRIX_GLM_PF_MLA_GEMM`. **Default:** 3 ([v3](#glm-pf-mla-gemm-v3)); 2 selects v2.

The MLA query absorption and output projection GEMMs keep every output's chain (k ascending from +0) with a 128-row x
64-column tile, A staged transposed and the F16 weight widened to f32 once per tile, 8 x 4 outputs per thread.

- **Preconditions:** Exact chunked prefill (the legacy MLA pair keeps its own kernels).
- **Automatic selection:** Unset resolves to 3 (v3, same bits); `--baseline` and STRIX_GLM_PF_MLA_GEMM=2 select v2. Explicit values win.
- **Fallback notice:** None.
- **Exactness evidence:** Absorbed queries and outputs bitwise equal to v1 and to the decode kernel on the prefill gate.
- **Off switch:** STRIX_GLM_PF_MLA_GEMM=1
- **Measured gain:** absorb 6.1 -> 4.6 and output 4.1 -> 3.3 us/row per DSA layer (32 heads per rank)
- **Implementation / evidence:** [resolver](../src/glm/load/glm_rank_defaults.hpp)

<a id="glm-pf-mla-gemm-v3"></a>

### Prefill MLA absorb / output GEMM v3

**Engine:** `glm`. **Control:** `STRIX_GLM_PF_MLA_GEMM`. **Default:** 3.

The MLA absorb and output GEMMs run as 128-row x 128-column VALU tiles (8 x 8 outputs per thread) with the column
tile fastest in the grid, so the CTAs that share one A tile run back to back and read it from L2. Every output keeps
the v2 chain (k ascending from +0, fmaf), so the result has the same bits as v2.

- **Preconditions:** Exact chunked prefill (the legacy MLA pair keeps its own kernels).
- **Automatic selection:** Unset resolves to 3; the engine default provides it; the resolver reports it. Explicit values win; values other than 1, 2 and 3 are rejected.
- **Fallback notice:** None.
- **Exactness evidence:** Bitwise: every arm on both ranks of the pair equals the public exact anchors at 8K and 32K (prefill logits and state).
- **Off switch:** STRIX_GLM_PF_MLA_GEMM=2 (v2) or 1 (legacy tiled GEMM); --baseline selects v2
- **Measured gain:** Two-node pair, alternating arms: MLA GEMM time per rank 0.715 -> 0.425 s at 8K (-41 %), 2.853 -> 1.628 s at 32K (-43 %); TTFT 8,192 tokens 15.34 -> 15.05 s (534 -> 544 tok/s, -1.9 %), 32,768 tokens 62.36 -> 60.91 s (525 -> 538 tok/s, -2.3 %)
- **Implementation / evidence:** [resolver](../src/glm/load/glm_rank_defaults.hpp), [prefill kernels](../src/glm/prefill/glm_prefill.hip)

<a id="glm-pf-dense-rows-v3"></a>

### Prefill dense rows v3 (grouped projections)

**Engine:** `glm`. **Control:** `STRIX_GLM_PF_DENSE_ROWS=3`. **Default:** superseded by v4 (`STRIX_GLM_PF_DENSE_ROWS=3` selects it).

Up to three dense-row projections of the same input (KDA f_a / g_a / b, indexer wk / gate / weights_proj) run in one
launch with a 128-row x 64-column tile, so x is read once per tile for all of them. Each output keeps the v2 chain
(acc = +0, ascending k, fmaf with the same weight conversion). Single projections (router, KDA f_b / g_b) measured at
parity and keep the v2 tile.

- **Preconditions:** Exact chunked prefill.
- **Automatic selection:** None since v4 became the default; `STRIX_GLM_PF_DENSE_ROWS=3` selects it. Values other than 1, 2, 3 and 4 are rejected.
- **Fallback notice:** None.
- **Exactness evidence:** Device test v3 == v2 bitwise over every tile and the grouped production shapes (417 checks, 0 failures); logits bitwise equal on both ranks at 8K across v3 / v2 / v1.
- **Off switch:** STRIX_GLM_PF_DENSE_ROWS=2 (v2) or 1 (v1)
- **Measured gain:** TTFT at 8,192 tokens at parity with v2 within noise (14.29 vs 14.33 s; a second pair run 14.80 vs 14.72 s, medians of two runs; 14.49 s with v1). Grouped calls at 8192 rows: KDA 9.33 -> 6.77 ms, indexer 8.98 -> 6.62 ms; at 4096 rows 4.17 -> 2.89 ms and 4.14 -> 2.83 ms
- **Implementation / evidence:** [resolver](../src/glm/load/glm_rank_defaults.hpp), [prefill kernels](../src/glm/prefill/glm_prefill.hip)

<a id="glm-pf-dense-rows-v4"></a>

### Prefill dense rows v4 (shared pipelined FMA-rows core)

**Engine:** `glm`. **Control:** `STRIX_GLM_PF_DENSE_ROWS`, `STRIX_GLM_PF_DENSE_FORM`. **Default:** 4.

The exact dense-row projections (router, KDA, indexer) run on the shared FMA-rows core (`src/core/fma_rows.hpp`): the same ascending fmaf chain per (row, output), with the global loads of the next step issued right after the barrier and held in registers while the wave runs the current FMAs from LDS, and one barrier per stage instead of two. The core picks the physical form per shape from measurements. From 4096 rows, chains of up to 128 inputs keep the activation tile resident in LDS and walk 16 column blocks per work group, and long chains use a 64-row tile (three projections per work group for grouped calls). Below 4096 rows it uses a 128-row tile (16-input stages for short chains), or a 64-row tile when the call has fewer work groups than compute units.

- **Preconditions:** Exact chunked prefill; chains of at most 4096 inputs (longer chains keep the version 3 route). The opt-in `STRIX_GLM_PF_AUX_DENSE=1` lane only runs with `STRIX_GLM_PF_DENSE_ROWS=3`.
- **Automatic selection:** Unset resolves to 4; the engine default provides it; the resolver reports it. Explicit values win. The form is automatic (rows, chain length, group size); `STRIX_GLM_PF_DENSE_FORM=1..7` forces one form where the shape admits it (1 / 2 = 128- / 64-row tile, 3 = three projections per work group, 4 / 5 / 6 = resident activations with 16 / 8 / 4 column blocks, 7 = 128-row tile with 16-input stages), 0 or unset = automatic.
- **Fallback notice:** None.
- **Exactness evidence:** Device test strix-hip-fma-rows-tests: every form byte-identical to v3 over ragged groups, row and column tails, F16 / BF16 / F32 weights, weight row offsets and the production shapes, guard rows untouched (388 + 424 checks on a second node with the final selection, 0 failures); two-node FAST run at 8,192 tokens: logits and state hashes equal to version 3. Exact two-node run at 8,192 tokens (one arm per run, order v3 / v4 / v4 / v3, first run discarded as a cold start): logits, state and token hashes equal in every run; prefill 12.68 and 12.69 s with v4 against 12.81 s with v3 (646 against 640 tokens/s; 3.76 / 3.88 against 3.90 / 3.98 million GPU clock cycles per token on the two nodes)
- **Off switch:** STRIX_GLM_PF_DENSE_ROWS=3
- **Measured gain:** Kernel fixture (one node, interleaved whole-call medians, outputs byte-identical to v3): KDA f_a + g_a + b (4096 inputs, 320 outputs) 3.17 -> 2.56 ms at 4096 rows and 7.04 -> 5.00 ms at 8192 rows; KDA f_b (128 inputs, 8192 outputs, 4096 rows) 4.09 -> 1.71 ms, g_b (4096 outputs) 2.18 -> 0.96 ms; router (4096 inputs, 288 outputs, 4096 rows) 3.03 -> 2.74 ms, at 8192 rows 6.76 -> 4.88 ms; f_b at 8192 rows 12.87 -> 3.14 ms; grouped call at 1024 rows 0.56 -> 0.37 ms and at 256 rows 0.38 -> 0.15 ms. End to end: the two-node FAST run at 8,192 tokens gives the same logits and state hashes with version 4 (that path only runs the router and indexer projections here, so no TTFT change is claimed); the exact-mode end-to-end run is pending, which is why the default stays 3
- **Implementation / evidence:** [shared core](../src/core/fma_rows.hpp), [adapter](../src/glm/prefill/glm_prefill.hip), [device test](../tests/hip_fma_rows_tests.hip)

<a id="glm-pf-dense-rows-v2"></a>

### Prefill dense rows v2

**Engine:** `glm`. **Control:** `STRIX_GLM_PF_DENSE_ROWS=2`. **Default:** superseded by v3, which keeps the v2 tile for single projections.

Exact dense-row GEMV tiles of the chunked prefill with a new schedule: 8 x 4 independent chains per thread, packed F16 /
BF16 weight loads and 32- / 64-column tiles chosen by shape. Each output keeps its chain (acc = +0, ascending k, fmaf
with the same weight conversion). Calls with more than 4096 inputs (the 16384-long F32 chains of the legacy mHC path,
`STRIX_GLM_PF_HC=1`) keep the v1 tile.

- **Preconditions:** Exact chunked prefill.
- **Automatic selection:** Selected explicitly with 2; single projections use this tile under the default 3.
- **Fallback notice:** None.
- **Exactness evidence:** Device test v2 == v1 bitwise over the production shapes (80/80); logits and state bitwise equal v1 on both ranks of the pair at 1K and 8K.
- **Off switch:** STRIX_GLM_PF_DENSE_ROWS=1
- **Measured gain:** 8K TTFT 15.06 -> 14.92 s (544 -> 549 tok/s, -0.9 %), 1K warm 2.80 -> 2.75 s (366 -> 372 tok/s, -1.9 %), every v2 arm faster than every v1 arm; KDA f_b / g_b (128 -> 4096) 1.19-1.21x at 8192 rows
- **Implementation / evidence:** [resolver](../src/glm/load/glm_rank_defaults.hpp)

<a id="glm-pf-kda-pack"></a>

### Prefill KDA q/k/v projections in the packed layout

**Engine:** `glm`. **Control:** `STRIX_GLM_PF_KDA_PACK`. **Default:** 0.

With the exact linear core, each of the KDA attention's q, k and v projections writes its column block of the
[R][q | k | v] layout the KDA scan reads (row stride 3C), so the separate pack kernel and its copy are gone. Same
arithmetic per output; only the output placement changes.

- **Preconditions:** Exact chunked prefill with the exact linear core (the default) and supported q/k/v weights; the WMMA tier and the non-exact linears keep contiguous projections + pack.
- **Automatic selection:** Unset or 0 writes the packed layout directly; explicit values other than 0 and 1 are rejected.
- **Fallback notice:** None.
- **Exactness evidence:** Bitwise: every arm on both ranks of the pair equals the public exact anchors at 1K and 8K (logits digests).
- **Off switch:** STRIX_GLM_PF_KDA_PACK=1 restores contiguous projections + pack
- **Measured gain:** Two-node pair TTFT, five alternating fresh-process arms: 8,192 tokens 15.06 -> 14.92 s (544 -> 549 tok/s, -0.95 %), 1,024 tokens 2.80 -> 2.78 s (366 -> 368 tok/s, -0.7 %)
- **Implementation / evidence:** [prefill path](../src/glm/prefill/glm_pf_path.hip)

<a id="glm-pf-scores-v3"></a>

### Prefill MLA scores v7

**Engine:** `glm`. **Control:** `STRIX_GLM_PF_SCORES`. **Default:** 7.

Exact MLA score kernel (same bits as v5, v4, v3 and v2): one lane per two list entries with every head's chain in
registers, the absorbed query read through scalar registers, the entries' latent straight from memory. v6 issues v5's
inner step as hand-paired dual FMAs (the two entries of a lane share each query register; compact register layout, four
heads interleaved per block, generated by `tools/gen_selected_exact_mla_scores_vopd.py`; shared form `src/attn_core/selected_exact_mla.hpp`). v7 launches v6's CTAs in groups of 256 rows
x the 5 list tiles (rows fastest inside a group), so the CTAs in flight are adjacent rows' same list tile: their sorted
selections overlap and share latent lines in L2, while a row's absorbed query is still reused within its group. Heads
64 keep v5.

- **Preconditions:** Exact chunked prefill and supported score geometry.
- **Automatic selection:** Unset resolves to 7; the resolver reports it. Explicit values win.
- **Fallback notice:** Outside supported geometry, keep the supported exact dispatch; invalid explicit combinations fail. No general per-item decline line.
- **Exactness evidence:** Bitwise equal to v6 and v3 on the kernel fixtures; complete same-identity tokens plus logits/state digests on the pair.
- **Off switch:** STRIX_GLM_PF_SCORES=6 (v6), =5 (v5), =4 (v4), =3 (v3) or =2 (v2)
- **Measured gain:** v7 4.90 / 6.08 / 7.87 / 9.89 vs v6 4.96 / 8.42 / 9.41 / 10.46 us/row per DSA layer at chunk positions 0 / 4096 / 12288 / 28672 (-1 / -28 / -16 / -5 %; groups of 16 or 64 rows gained less, all rows at once lost 38 % at position 0); rank 0 of a 32K pair prefill 2.59-2.60 -> 2.26-2.28 s in scores, 32K TTFT 65.68 -> 65.54 s (-0.2 %, mean of both run orders, not slower); at 8K scores 0.533 -> 0.485 s, TTFT 16.23 -> 16.12 s (-0.6 %). v6 3.40 / 8.27 / 10.38 vs v5 4.57 / 9.27 / 11.39 us/row per DSA layer at chunk positions 0 / 4096 / 28672 (-26 / -11 / -9 %); v5 was 8.6-11.5 vs 14.0 for v4 at 4096..28672, v4 -8..-17 % vs v3, v3 -22 % vs v2. Rank 0 of a 32K pair prefill 2.94-2.99 -> 2.61-2.63 s in scores. Together with KDA scan v3 on the two-node pair: 32K TTFT 68.76 -> 67.72 s (-1.5 %, mean of both run orders), logits bitwise equal on both ranks
- **Implementation / evidence:** [resolver](../src/glm/load/glm_rank_defaults.hpp)

<a id="glm-pf-kda-scan-v3"></a>
<a id="glm-pf-kda-scan-v5"></a>
<a id="glm-pf-kda-scan-v6"></a>

### Prefill KDA scan v6

**Engine:** `glm`. **Control:** `STRIX_GLM_PF_KDA_SCAN`. **Default:** 6.

The token-sequential KDA recurrence of a prefill chunk keeps every lane's chains and the 128-key pairing tree; the two
tree levels that cross lanes of a quad (q ^ 2, q ^ 1) read the partner's value through quad DPP moves instead of
`ds_bpermute` shuffles, which takes four LDS round trips off every token's serial path (v3). v5 also takes the batch
fill off the serial path: the next 8 tokens' q / k / g are loaded into registers while the current tokens run and are
stored into the other half of a double LDS buffer (24 KB in all), one barrier per batch. v6 removes the separate prep
launch: each token's raw row is staged in LDS and the conv, SiLU, norms, gate and beta of v5's prep kernel run inside the
scan's batch fill (32,576 B of LDS, 186 VGPRs, 2 workgroups per CU as v5); the non-finite test is taken once on the final
state (non-finite values are absorbing).

- **Preconditions:** Exact chunked prefill.
- **Automatic selection:** Unset resolves to 6; the resolver reports it. Explicit values win.
- **Fallback notice:** None.
- **Exactness evidence:** Raw scan outputs, outputs and states after every chunk bitwise equal to v1 and to the decode kernel on the prefill gate (real and synthetic weights, special rows).
- **Off switch:** STRIX_GLM_PF_KDA_SCAN=5 (v5), =3 (v3) or =1 (v1)
- **Measured gain:** v6 prep + conv + scan 2.02 -> 1.82 us/row per KDA layer at C=4096 (2.00 -> 1.82 at C=2048; layer bench, v5 and v6 paired per repetition; v6 bitwise == decode on the prefill gate, 52 checks); v5 1.18-1.20 vs v3 1.23-1.25 us/row per KDA layer (-3.7 %); rank 0 of an 8K pair prefill 0.355 -> 0.340 s in the scan, 8K TTFT 16.60 vs 16.60 s (mean of 8 arms, both run orders: neutral); v3 1.84-1.93 -> 1.23-1.28 us/row per KDA layer at chunk positions 0 / 4096 / 28672 (-33 %); rank 0 of an 8K pair prefill 0.534 -> 0.355 s in the scan, of a 32K one 2.15-2.22 -> 1.43-1.44 s; 8K TTFT 16.63 -> 16.34 s (-1.7 %, alone). Together with MLA scores v6: 32K TTFT 68.76 -> 67.72 s (-1.5 %, mean of both run orders), logits bitwise equal on both ranks
- **Implementation / evidence:** [resolver](../src/glm/load/glm_rank_defaults.hpp)

### Prefill pipeline and async exchange start

**Engine:** `glm`. **Control:** `STRIX_GLM_PF_PIPELINE`, `STRIX_DIST_ASYNC_START`. **Default:** 2 / 1.

Overlap two whole layers of the chunked prefill, and start the host exchange asynchronously so it hides behind compute
(only the pipeline uses the async start; other engines keep the ordinary start unless they set the variable).

- **Preconditions:** Exact chunked prefill on two ranks; full-host chunked exchange path.
- **Automatic selection:** The rank app sets both when unset; explicit values win.
- **Fallback notice:** Other exchange paths use the ordinary start.
- **Exactness evidence:** Prefill gate bitwise to the reference row-by-row prefill (token, logits, all state bytes); TTFT logits equal on both ranks at 1K/8K/32K.
- **Off switch:** STRIX_GLM_PF_PIPELINE=1, STRIX_DIST_ASYNC_START=0, or --baseline
- **Measured gain:** 8K about -4 %; the exchange is fully hidden (GPU idle per 2K prefill 0.97 to 0.09 s)
- **Implementation / evidence:** [resolver](../src/glm/load/glm_rank_defaults.hpp)

### Prefill chunk rows 4096

**Engine:** `glm`. **Control:** `--max-rows`. **Default:** 4096 fallback when the automatic 8192-row budget does not fit (baseline 1024).

Process prefill in 4096-row chunks.

- **Preconditions:** Exact chunked prefill.
- **Automatic selection:** See [memory-admitted chunk rows](#glm-max-rows-auto); `--max-rows 4096` or
  `STRIX_GLM_MAX_ROWS_AUTO=0` fixes this size; `--baseline` uses 1024.
- **Fallback notice:** None.
- **Exactness evidence:** Logits equal to the reference prefill on both ranks at 1K/8K/32K.
- **Off switch:** --max-rows 2048 / 1024, or --baseline
- **Measured gain:** with the pipeline on: 8K 35.1 s at 1024, 32.1 s at 2048, 30.1-30.8 s at 4096; 32K 136.7 to 128.4 s vs 2048
- **Implementation / evidence:** [resolver](../src/glm/load/glm_rank_defaults.hpp)

<a id="glm-mtp-spec"></a>

### MTP self-speculation

**Engine:** `glm`. **Control:** `--mtp; --mtp-spec; STRIX_GLM_MTP_SPEC; STRIX_GLM_SPEC_XCH; STRIX_GLM_SPEC_KDA_TREE`. **Default:** on (Xfer verify exchange, KDA tree 2, adaptive K).

The model's own MTP layer drafts tokens that the target verifies in the normal `--decode` path; the prompt fills the MTP
cache in chunks during prefill. Committed tokens are the target's greedy tokens.

- **Preconditions:** Two-rank TP2 decode with the model's MTP layer; both ranks must agree on the configuration (checked at start).
- **Automatic selection:** The resolver item mtp-spec is on unless switched off; `--print-effective-config` shows `mtp-spec=1`.
- **Fallback notice:** A rank disagreement on the speculative configuration stops at start instead of decoding.
- **Exactness evidence:** Full token vectors and prompt logits equal --mtp 0 on 7 prompts, both ranks; MTP-fill prefill equals the row-by-row bootstrap; speculative runs exact in every arm with identical adaptive decisions on both ranks.
- **Off switch:** --mtp 0 (or --mtp-spec 0, STRIX_GLM_MTP_SPEC=0, --baseline); STRIX_GLM_SPEC_XCH=comm and STRIX_GLM_SPEC_KDA_TREE=1 restore the previous verify exchange and tree
- **Measured gain:** Decode chat / code / JSON 40.3-40.6 -> 26.98 / 22.46 / 24.98 ms/token (1.50x / 1.79x / 1.62x); cost: TTFT 8K +2.9 %, 32K +8.7 % (MTP cache fill)
- **Implementation / evidence:** [resolver](../src/glm/load/glm_rank_defaults.hpp), [spec runtime](../src/glm/spec/glm_spec_run.cpp)

`STRIX_GLM_MOE_PIPE=1` is included as an opt-in experiment (default off, not yet gated); the fused decode HC norm
(`STRIX_GLM_HC_NORM`) is now a default, see [below](#glm-hc-norm-fused).

<a id="glm-mtp-arbiter"></a>

### MTP and context lookup selection

**Engine:** `glm`. **Control:** `STRIX_SPEC_ARBITER`. **Default:** on.

The CLI and lone-lane MTP loop use the shared arm selector to choose between
the bundled MTP head, one-row verification, and context lookup and copy.
Both ranks use the same published pass costs. In a mixed verify pass each
greedy lane has its own context index and selector. The target verifies each
proposal and commits the greedy-equal prefix.

`STRIX_SPEC_ARBITER=0` keeps the MTP chain as the only drafter.

<a id="glm-pf-indexer-v2"></a>

### Prefill indexer scores v3 and select v2

**Engine:** `glm`. **Control:** `STRIX_GLM_PF_IDX`, `STRIX_GLM_PF_SELECT`. **Default:** 3 / 2.

Scores v3: 8 rows share the pooled keys staged once per block, and each row's queries and head weights come through
scalar registers (same dot and head chains as v2). Select v2: the same top-512 lists (ties by ascending pool, pools
ascending, then the tail) with a parallel radix digit search and ballot compaction instead of a serial digit walk.

- **Preconditions:** Exact chunked prefill; only rows with more than 512 pools score and select.
- **Automatic selection:** Unset resolves to 3 / 2; the engine default provides them; the resolver reports them. Explicit values win.
- **Fallback notice:** None; unknown explicit values fall back to the default.
- **Exactness evidence:** Keys, scaled head weights, token lists and counts bitwise equal to scores v2 / select v1 and to the decode indexer on the prefill gate.
- **Off switch:** STRIX_GLM_PF_IDX=2 (v2) or =1 (v1); STRIX_GLM_PF_SELECT=1
- **Measured gain:** at chunk position 28672 (8192 pools): scores 5.3 vs 9.6, select 0.38 vs 0.99 us/row per DSA layer; at 4096: 1.17 vs 1.81 and 0.08 vs 0.50
- **Implementation / evidence:** [29-item resolver](../src/glm/load/glm_rank_defaults.hpp)

<a id="glm-pf-hc-fuse"></a>

### Prefill fused mHC expand + norm

**Engine:** `glm`. **Control:** `STRIX_GLM_PF_HC_FUSE`. **Default:** 1.

The hyper-connection expansion at the end of a prefill sublayer also computes the next site's per-row RMS factor rr
(each lane keeps the outputs it owns in the norm and runs the same fmaf chain in ascending order and the same LDS tree);
the next site's 24 mixing chains read X * rr as they stage it, so the normalized 4-copy stream F is never written or
read back. `=2` is a split profiling control (unfused expand, then the factor alone); `STRIX_GLM_PF_HC_COLS=8` splits
the chain's 24 outputs over three CTAs (same bits).

- **Preconditions:** Exact chunked prefill with the v2 hyper-connection sites (the default); `STRIX_GLM_PF_HC=1` keeps the v1 sites unfused.
- **Automatic selection:** Unset resolves to 1 (engine default); the resolver reports it. Explicit values win.
- **Fallback notice:** None.
- **Exactness evidence:** Fused expand + normed chains bitwise equal to the unfused expand + v2 / v1 sites on the prefill gate (fixture-free mode included; only NaN payloads may differ in flagged runs); pair logits bitwise.
- **Off switch:** STRIX_GLM_PF_HC_FUSE=0, or --baseline
- **Measured gain:** Two-node pair TTFT, ABBA x2: 1K -1.1 %, 8K -1.3 %
- **Implementation / evidence:** [resolver](../src/glm/load/glm_rank_defaults.hpp), [prefill kernels](../src/glm/prefill/glm_prefill.hip)

<a id="glm-pf-sumexp"></a>

### Prefill TP2 partial sum on load in the fused mHC expand

**Engine:** `glm`. **Control:** `STRIX_GLM_PF_SUMEXP`, `STRIX_GLM_PF_HC_HOIST`. **Default:** 1, 1.

The pipelined prefill seam no longer writes p0 + p1 back into the partial buffer before the fused expand + norm reads it.
The exchange hands both partials (rank order) to a pair variant of the fused expand kernel, which forms y = p0 + p1 with
the exchange's sum expression on load; the summed rows are never stored. The receive staging (or the remote half region)
is released after the expand, so the next exchange still overlaps the following FFN / attention. `STRIX_GLM_PF_HC_HOIST`
places the expand's loads ahead of its dependent steps (`=2` adds restrict qualifiers); every expression and its order
are unchanged.

- **Preconditions:** Exact chunked prefill with async half regions and the fused `STRIX_GLM_PF_HC_FUSE=1` form.
- **Automatic selection:** Unset resolves to 1 for both; the resolver reports `STRIX_GLM_PF_SUMEXP`. Explicit values win; other values are rejected.
- **Fallback notice:** None.
- **Exactness evidence:** Pair kernel bitwise equal to the sum followed by the fused expand over the device stress set (35 checks, 0 failures); hoist placements 0 / 1 / 2 bitwise (47 checks, 0 failures); pair logits bitwise on both ranks at 1K, 8K and 32K.
- **Off switch:** STRIX_GLM_PF_SUMEXP=0 (sum, then the fused expand, previous seam order); STRIX_GLM_PF_HC_HOIST=0; --baseline
- **Measured gain:** Seam sum + fused expand 4.26 -> 3.91 ms per call (-8.2 %); 8,192-token TTFT unchanged within noise (14.34-14.40 s on both arms)
- **Implementation / evidence:** [resolver](../src/glm/load/glm_rank_defaults.hpp), [prefill kernels](../src/glm/prefill/glm_prefill.hip), [engine seam](../src/glm/engine/engine.hip)

<a id="glm-pf-mixnorm"></a>

### Prefill mHC mix collapse + norm in one kernel

**Engine:** `glm`. **Control:** `STRIX_GLM_PF_MIXNORM`. **Default:** 1.

At every v2 hyper-connection site of the exact prefill, the collapse of the 4-copy stream and the BF16 RMSNorm that
follows run in one kernel with one block per row: the collapsed row stays in registers and is normalized with the
same lane mapping, reduction tree and rounding as the separate norm kernel, so the collapsed row is never written or
read back. Covers the plain sites and the sites already fed by the fused expand + norm.

- **Preconditions:** Exact chunked prefill with the v2 hyper-connection sites (the default); `STRIX_GLM_PF_HC=1` keeps the two kernels.
- **Automatic selection:** Unset resolves to 1; the engine default provides it; the resolver reports it. Explicit values win; values other than 0 and 1 are rejected.
- **Fallback notice:** None.
- **Exactness evidence:** Device gate bitwise against the two-kernel path over 1 to 4096 rows and special values (only propagated NaN payloads may differ, positions equal); pair logits bitwise equal the anchors at 1K, 8K and 32K.
- **Off switch:** STRIX_GLM_PF_MIXNORM=0, or --baseline
- **Measured gain:** Two-node pair TTFT, alternating arms: 8,192 tokens 15.07 -> 14.95 s (544 -> 548 tok/s, -0.8 %), 32,768 tokens 63.23 -> 62.23 s (518 -> 527 tok/s, -1.6 %)
- **Implementation / evidence:** [resolver](../src/glm/load/glm_rank_defaults.hpp), [prefill kernels](../src/glm/prefill/glm_prefill.hip)

<a id="glm-pf-hc-expand-bw"></a>

### Prefill mHC expand + norm on the shared row expansion

**Engine:** `glm`. **Control:** `STRIX_GLM_PF_HC_EXPAND_BW`. **Default:** 1.

The fused hyper-connection expand + next-site norm of the exact prefill runs on the shared row-expansion kernel
(`src/core/hc_expand_rows.hpp`) through a GLM policy: one token row per work-group, the row's mixing weights held in
registers, X and y read once through restrict pointers, streaming loads of X and stores of Xo. Every expression and its
order are those of the one-row kernel (including the TP2 pair sum formed on load), so the bits are unchanged. Ranges that
break the restrict contract (an output overlapping an input, misaligned rows) keep the one-row kernel. It replaces the
earlier model-private two-rows-per-block kernel (`STRIX_GLM_PF_HC_EXPAND_ROWS`, removed).

- **Preconditions:** Exact chunked prefill with the fused expand + norm (`STRIX_GLM_PF_HC_FUSE=1`, the default).
- **Automatic selection:** Code default 1; the resolver reports it. Explicit values win; values other than 0 and 1 are rejected.
- **Fallback notice:** None (a range outside the restrict contract runs the one-row kernel, same bits).
- **Exactness evidence:** Device fixture bitwise against the original one-row kernel (payload, guards and flag by memcmp, special values, the pair-sum path, the mapped receive view); pair logits, state and token digests equal at 8K.
- **Off switch:** STRIX_GLM_PF_HC_EXPAND_BW=0, or --baseline
- **Measured gain:** None in wall time: two-node pair, 8,192 tokens, ABAB with two prefills per process, prefill cold / warm 13.84 / 14.56 s (two-row kernel) vs 13.81 / 14.50 s, within the spread of each arm. The traced per-call time fell 10.8 -> 2.2 ms, but that is the GPU share each kernel got while the other prefill stream ran; isolated, the shared kernel costs the same as the one-row kernel. The change removes a model-private kernel family.
- **Implementation / evidence:** [resolver](../src/glm/load/glm_rank_defaults.hpp), [prefill kernels](../src/glm/prefill/glm_prefill.hip), [shared row expansion](../src/core/hc_expand_rows.hpp), [GLM policy](../src/glm/prefill/glm_hc_expand_bw.inc)

<a id="glm-pf-staged"></a>

### Staged prefill exchange

**Engine:** `glm`. **Control:** `STRIX_GLM_PF_STAGED`. **Default:** 1.

The pipelined prefill exchanges copy each partial into the communicator's coherent TX staging view with one kernel on
the compute stream and sum the peer's rows straight from the RX view (same p0 + p1 adds in rank order), instead of the
chunked asynchronous D2H / H2D copies, which a side stream only gets between the long prefill kernels. Staged and
chunked framings do not interoperate, so both ranks vote once before the first pipelined layer and use the staging
views only if both offer them; stderr reports the outcome.

- **Preconditions:** Exact chunked prefill on two ranks with the pipeline and async exchange start; host exchange path with staging views.
- **Automatic selection:** Unset resolves to 1 (engine default); the resolver reports it. Explicit values win.
- **Fallback notice:** If either rank does not offer the staging views (or has it off), both use the chunked copies.
- **Exactness evidence:** Prefill anchors exact on the pair (16/16); logits bitwise against STRIX_GLM_PF_STAGED=0.
- **Off switch:** STRIX_GLM_PF_STAGED=0, or --baseline
- **Measured gain:** Two-node pair warm TTFT, ABBA: 1K 2.856 / 2.860 -> 2.832 / 2.838 s (-0.8 %), 8K 15.43 / 15.41 -> 15.28 / 15.25 s (-0.9 %), every staged arm below every unstaged arm; 32K neutral (63.07 vs 63.13 s, one pair, logits identical). Default-on prefill with all three pair levers: 1K 2.83 s, 8K 15.27 s, 32K 63.1 s
- **Implementation / evidence:** [resolver](../src/glm/load/glm_rank_defaults.hpp), [engine](../src/glm/engine/engine.hip)

<a id="glm-hc-norm-fused"></a>

### Decode fused HC norm

**Engine:** `glm`. **Control:** `STRIX_GLM_HC_NORM`. **Default:** 1 (set by the rank app).

R1b decode fuses the hyper-connection finish (hc_fin) with the following RMSNorm in one kernel.

- **Preconditions:** R1b decode with HC variant 4 (`STRIX_GLM_R1B_HC=4`, the default); any other variant keeps its unfused path.
- **Automatic selection:** The rank app sets 1 when unset; explicit values win.
- **Fallback notice:** None.
- **Exactness evidence:** Tokens and R8 rows equal the reference.
- **Off switch:** STRIX_GLM_HC_NORM=0, or --baseline
- **Measured gain:** Pair ABA x2: C1 MTP decode -2.3 %, R8 -3.1 %
- **Implementation / evidence:** [resolver](../src/glm/load/glm_rank_defaults.hpp), [R1b kernels](../src/glm/engine/glm_r1b.hip)

<a id="glm-hc-site"></a>

### Decode one-launch mHC site

**Engine:** `glm`. **Control:** `STRIX_GLM_HC_SITE`. **Default:** 1 (engine default).

At one decode row the fused HC norm site (row norm, 64 block partials, finish + RMSNorm) runs as one kernel instead of
three. Every workgroup recomputes the row norm with the same 256 lane chains and tree, computes its block partials, and the
last workgroup to arrive runs the unchanged finish. 2 = also two launches at 2..8 rows (opt-in: measured slower at R8).

- **Preconditions:** the fused HC norm (`STRIX_GLM_HC_NORM=1`, the default); one stream at a time (module scratch).
- **Automatic selection:** one row only; 2..8 rows keep the three launches.
- **Fallback notice:** None.
- **Exactness evidence:** Device gate: F / mix / xc / xn bitwise equal to the three-launch site at 1..8 rows, real rows,
  queued repeats; pair decode tokens and R8 rows equal the reference on both ranks.
- **Off switch:** STRIX_GLM_HC_SITE=0, or --baseline
- **Measured gain:** Pair, fresh process per arm, --mtp 0: C1 -1.45 % (39.72 / 39.71 -> 39.12 / 39.16 ms/token); R8 unchanged
- **Implementation / evidence:** [resolver](../src/glm/load/glm_rank_defaults.hpp), [R1b kernels](../src/glm/engine/glm_r1b.hip)

<a id="glm-step-flag"></a>

### Decode step flag checked with the head

**Engine:** `glm`. **Control:** `STRIX_GLM_STEP_FLAG`. **Default:** 1 (engine default).

A plain decode step no longer syncs the host on the layers' non-finite flag before the head; the sticky flag is checked
once with the head's, still before the argmax exchange and before any token is returned. Verify, MTP and prefill keep
their checks.

- **Preconditions:** plain decode steps (no speculative verify).
- **Automatic selection:** none.
- **Fallback notice:** None.
- **Exactness evidence:** No arithmetic change; pair decode tokens and R8 rows equal the reference on both ranks.
- **Off switch:** STRIX_GLM_STEP_FLAG=0, or --baseline
- **Measured gain:** Pair, fresh process per arm, --mtp 0: C1 -0.2 % (39.07 / 39.12 -> 39.00 / 39.03 ms/token); R8 within noise
- **Implementation / evidence:** [resolver](../src/glm/load/glm_rank_defaults.hpp), [engine](../src/glm/engine/engine.hip)

<a id="glm-pf-mtp-trim"></a>

### Prompt MTP trim (layer-45 cache producers only)

**Engine:** `glm`. **Control:** `STRIX_GLM_PF_MTP_TRIM`. **Default:** 1 (engine default).

Prompt rows of the MTP layer are teacher-forced only to fill its DSA cache; no caller reads their output (the terminal
row is recomputed by the drafter seed). They run only the cache producers (`eh_proj`, `in_norm`, `kv_a`, latent norm,
index key and gate, append) with the same kernels on the same inputs; the indexer `weights_proj`, query path, sparse
attention, o-proj, both all-reduces, router and MoE are skipped. The per-piece flag readback and synchronization are
unchanged.

- **Preconditions:** MTP on, chunked exact prefill (gemv), replicated DSA state; the same value on both ranks.
- **Automatic selection:** none; the KV-sharded DSA state, `--mtp 0` and the reference prefill keep the full pass
  (route receipt `glm.pf_mtp_trim` reports the effective value and reason).
- **Fallback notice:** None.
- **Exactness evidence:** Same kernels on the same inputs for every cache producer; pair 32.5K prompt + 128 decode: logits, state (layer 45 included) and 128-token hashes equal to STRIX_GLM_PF_MTP_TRIM=0.
- **Off switch:** STRIX_GLM_PF_MTP_TRIM=0, or --baseline
- **Measured gain:** Pair 32.5K prompt + 128 decode, exact: prefill 37.27 -> 36.10 s (+3.2 %, 872 -> 900 tok/s)
- **Implementation / evidence:** [resolver](../src/glm/load/glm_rank_defaults.hpp), [host contract](../src/glm/engine/glm_mtp_trim.hpp)

<a id="glm-pf-wire-bf16"></a>

### BF16 prefill wire for the sequence-parallel exchanges (glm-pf-wire-bf16-v1)

**Engine:** `glm`. **Control:** `STRIX_GLM_PF_WIRE_BF16`. **Default:** on under `--profile fast` and `--profile turbo`
on the two-rank HIP pair (gfx1151); off under `--profile exact` and `--baseline`.

The per-layer all-gather and reduce-scatter of the TP2 sequence-parallel prefill travel as BF16 images, rounded to
nearest even by the shared xport codec. Every row sum is `rne(rank 0) + rne(rank 1)` whichever rank owns it. The final
hidden gathers (LM head, MTP prompt cache, drafter seed) stay FP32. Each AG/RS payload is half its FP32 bytes.

- **Preconditions:** two ranks, unsharded sequence-parallel `gemv` prefill, the same value on both ranks (the wire
  plan refuses an FP32 peer).
- **Automatic selection:** a startup-scope ladder row (backend `hip`, device `gfx1151`; TURBO nests the FAST cell); one rank, the reference
  prefill, `STRIX_GLM_PF_SEQPAR=0` and the KV shard decline to FP32 (`effective prefill-wire` reports it).
- **Fallback notice:** None.
- **Exactness evidence:** FAST identity (BF16 rounding of the layer exchanges). FAST gate v2 PASS on two gfx1151 ranks, absolute bars, no null floor: 10 held-out windows, 2,295 scored rows, MoE route replay and free-running; pooled KL 0.00421, top-1 0.9795, dNLL -0.00166 (se 0.00215); class prompt <= 4K (1,275 rows) PASS; class prompt <= 16K (1,020 rows) KL 0.00379, top-1 0.9814, dNLL +0.00093, PASS. OFF and EXACT keep the FP32 messages.
- **Off switch:** STRIX_GLM_PF_WIRE_BF16=0, --profile exact, or --baseline
- **Measured gain:** FAST, pair, 32.5K-token prompt, wire on vs off: EXL3 prefill -1.44 s, 935.9 tok/s (x1.04); stored fast_i4 pack 952.5 tok/s; MTP acceptance 97 % at depth 1, 88 % at depth 2
- **Implementation / evidence:** [design and qualification](engine/prefill/glm-wire-bf16.md), [profile row](../include/strix/glm_pair_profile_table.hpp), [resolver](../src/glm/load/glm_rank_defaults.hpp)

<a id="glm-pf-wmma-x"></a>

### FAST WMMA prefill bundle (glm-pf-wmma-x)

**Engine:** `glm`. **Control:** `STRIX_GLM_PF_WMMA`. **Default:** on under `--profile fast` (and `turbo`) for a two-rank
pair prompt of 1,024..8,192 tokens in the measured execution (below); off everywhere else. `STRIX_GLM_PF_WMMA=1` forces
it, `=0` keeps the exact cores.

The exact prefill's X3 linear calls run on `v_wmma_f32_16x16x16_f16` over the exact cores' FP16 operands: dense calls of
2048+ rows (X3 route) and the MoE gate/up/down of the V11/V14 route. Per (row, output) each stage of four 16-wide
k-units is one WMMA chain from +0, folded into an FP32 total with round-to-nearest adds; 128-row tiles with two output
tiles per wave (remainders on 64-row storage); the H128/svh epilogue, plan, transforms, activation and combine are the
exact path's. `STRIX_GLM_PF_WMMA_ROWS=64` and `STRIX_GLM_PF_WMMA_CP=1` select other tilings with the same bits. The
bundle also switches the MLA, KDA and sparse-attention cores to their WMMA forms (`mla_wmma`, `kda_wmma`, `attn_wmma`
inherit it).

| Engine | Device | Status |
|---|---|---|
| glm-5.3-flash, pair (`strix-glm5-rank`, `strix-glm5-serve`) | two Radeon 8060S (gfx1151), USB4 2x2x40 host transport | FAST/TURBO: ON for prompts of 1,024..8,192 tokens; TURBO also at the measured 31,258-token prompt; 8,193..131,072 tokens is a provisional band (`--allow-pending` only, unqualified) |
| glm-5.3-flash, one GPU or other topologies | any | exact cores (no receipt for that execution) |
| glm-5.3-flash, CUDA producer | sm_120 | not applicable (own profile table) |
| deepseek-v4.1-flash, minimax-m3.1-flash, qwen3.8-flash-next, qwen3.8-27b, hy4-flash, inkling2-mini, nemotron-3.5-bolt-e4b, ernie-5.5-flash-preview | any | not applicable (GLM prefill cores; their FAST rows are their own) |

- **Preconditions:** the ordinary pair workload: `--world 2`, comm exchange, MTP decode on (complete layer-45 head),
  R1b identity, chunked prefill with the 2-stage pipeline (routed or full scratch arena), 8,192-row chunks (`max-rows` auto admits
  them at about 112 GiB available memory; with 4,096-row chunks the exact cores run), one lane, a fresh whole prompt
  (served: greedy text request without a cached prefix), both ranks voting the same device class and link.
  Measured link layouts (`kMeasuredPrefillLayouts`): usb4-host 2x2x40, 2x1x40, 2x1x20 (both cables negotiated at
  20 Gb/s, host route) and `rdma-host-25+direct` (25 Gb/s RoCE v2 RDMA with GPU-direct). 2x1x20 edge ABBA, pair CLI,
  ordinary FAST execution (capacity 36,864, decode 64), exact cores vs the bundle, one arm per process, prefill seconds
  A/B/B/A: 1,024 2.25/1.69/1.69/2.18 (x1.31); 2,048 3.76/2.81/2.80/3.68 (x1.33); 2,049 3.95/2.82/2.84/3.89 (x1.39);
  4,096 6.91/4.79/4.79/6.71 (x1.42); 8,192 13.21/8.81/8.80/12.70 (x1.47) — every 2x1x20 ratio is at or above its
  row's (x1.31, x1.37). `rdma-host-25+direct` edge ABBA, same pair CLI procedure (capacity 36,864, decode 64, one arm
  per process, prefill seconds A/B/B/A): 1,024 2.03/1.56/1.58/2.06 (x1.30); 2,048 3.42/2.45/2.45/3.51 (x1.41); 2,049
  3.58/2.61/2.61/3.60 (x1.38); 4,096 6.41/4.36/4.34/6.43 (x1.48); 8,192 12.51/8.22/8.39/12.55 (x1.51), with A1==A2 and
  B1==B2 bit-identical logits/state hashes and 5/5 argmax first-token match (1,024 is x1.30 vs the x1.31 short-row
  receipt, within the 0.10 noise margin; all other edges exceed their row); outside the list the pair declines and runs
  the exact cores.
- **Automatic selection:** one shared resolver for the command line and the server. The FAST cell is qualified by its
  gate (below) and timed by a band receipt bound to the run's own execution (`profile::bind_band_receipts`): device
  gfx1151/Radeon-8060S, prefill, one lane, 2,049..8,192 tokens, x1.37 noise 0.10 (gated at 8,192 tokens; timed at
  8,192 (x1.50) and at the lower edge, pair CLI ABBA cold: 2,049 EXACT 3.83 / 3.82 s vs FAST 2.79 / 2.79 s x1.37,
  4,096 6.70 / 6.67 s vs 4.57 / 4.55 s x1.47; the row takes the lower ratio). A second band row covers 1,024..2,048 tokens with its own gate and timing: pair CLI, one load per arm, product route, 1,024 tokens EXACT 2.17 / 2.17 s vs FAST 1.66 / 1.67 s (x1.31), 2,048 tokens 3.52 / 3.54 s vs 2.62 / 2.64 s (x1.34), same argmax ids; the row takes x1.31. TURBO runs the FAST cell inside that
  band and its own literal receipt at 31,258 tokens. Each prompt prints
  `glm-pf-wmma-x profile=<p> prompt=<n> chunk=<rows> lanes=<n> scratch=<routed|full> effective=wmma|exact-cores (reason)` and the `strix-ladder/v1 pf_wmma`
  route that decided it.
- **Automatic fallback** keeps the exact prefill cores outside matching pair, prompt, chunk and lane
  receipts. The 31,258-token TURBO point covers only its recorded CLI execution.
- **Benchmark coverage** includes fresh 1,024..131,072-token prompts on the admitted pair.
  `--allow-pending` under FAST or TURBO opens the bundle for long prompts, smaller chunks and
  multiple workload lanes. Unsealed shapes report `unqualified benchmark opt-in`. Both ranks
  must agree. EXACT, baseline and `STRIX_GLM_PF_WMMA=0` exclude this benchmark arm.
  The promotion key retains the chunk and lanes and spells capacity as `context=request`.
  The long band requires its own gate and timing before sealing `glm-pair-pf-wmma-long-fast`.
- **Exactness evidence (1,024..2,048 band):** gate v2 with MoE route replay, pair, 8 windows (six of 2,048 and two of 1,024 tokens: prose, JSON, two 32K-document slices), 2,040 held-out rows: pooled KL 0.00001 (one-ulp null 0.00001), top-1 0.9995, dNLL -0.00038 (se 0.00016), free route-flip ratio 1.07; every window passes; TURBO limits pass too.
- **Exactness evidence:** FAST identity (new FP32 summation order). FAST gate v2 with MoE route replay, pair, 5 windows
  of 8,192 tokens (prose, JSON, two 32K-document slices), 1,275 held-out rows: pooled KL 0.00018 (one-ulp null
  0.00007), top-1 0.9969, dNLL -0.0013 (se 0.0009), free route-flip ratio 1.05; every window passes. Re-scored under the corrected gate on the held-out set tools/strix-gate/heldout/v1, no null floor: PASS in both classes, 2,304- and 8,192-token prompts, 9 windows, 2,295 rows; replay KL < 0.00001, top-1 0.9991; free-running KL 0.0039 / 0.0032, top-1 0.979 / 0.985 (one-ulp free null KL 0.0031 / 0.0026); two exact runs bitwise equal. The earlier free-running KL 0.363 came from two 11-19 windows where the exact arm's own one-ulp null reached KL 0.69 / 1.06: on such content free-running
  (no replay) KL is not discriminating on GLM, the exact arm's own one-ulp null flips routes as much. The product
  route's head dump is bitwise equal to the gated arm. Synthetic: WMMA vs FP64 2.5-2.8e-7 rel-L2 (exact X3
  1.9-8.2e-7); every WMMA tiling bitwise equal (hip_glm_pf_wmma_tests). OFF equals the exact 8K logits anchors on both
  ranks.
- **Off switch:** `STRIX_GLM_PF_WMMA=0`, `--profile exact`, or `--baseline`.
- **Measured gain:** pair, 8,192-token prompt, both ranks: exact cores 12.32 s -> bundle 8.23 s cold (x1.50; warm
  655 -> 1,000 tok/s); whole-call MoE -28..-29 %, dense 8192 rows -28..-32 %. TURBO receipts: 8K TTFT 15.45 -> 12.94 s
  (-16.3 %), 32K 62.3 -> 51.2 s (-17.8 %, mean of both run orders). FAST default (product command line
  `--profile fast` alone, same binary, one load per arm, cold): CLI 8,192 tokens EXACT 12.78 s -> FAST 8.54 s (x1.50,
  959 tok/s; head logits of the forced arm bitwise equal to the gate arm, EXACT bitwise unchanged); served 8,108-token
  prompt 889 tok/s (64 ids equal to the TURBO bundle record) vs 628 before.
- **Implementation / evidence:** [shared core](../src/moe_core/grouped_f16.hpp), [GLM adapter](../src/glm/prefill/glm_pf_wmma_x.hpp), [MoE](../src/glm/prefill/glm_pf_wmma_moe.inc), [test](../tests/hip_glm_pf_wmma_tests.hip)

<a id="glm-pf-wmma-live-fragments"></a>

### Folded F16 WMMA core: skip row fragments that hold no row

**Engine:** `glm` (shared core `moe_core::folded_f16`). **Control:** `STRIX_GLM_PF_WMMA_LIVE_FRAG`. **Default:** on wherever the FAST WMMA prefill cores run.

The folded F16 core (FP16 trellis weights x FP16 rows, K in 64-wide stages, one LDS stage, H128 epilogue) now lives once in
`src/moe_core/grouped_f16.hpp` with decode, fold, input and output traits; GLM binds its trellis decode and policies.
A ragged tile runs on the smallest row class that covers it (64 rows for 33-64, 128 rows for 65-128), so up to three
16-row fragments per wave hold no row. Their WMMA chains computed values that were never stored. The core now counts
the live fragments once per tile (wave-uniform) and skips the chains of the dead ones. Full tiles keep the branch-free
loop; only a wave with a dead fragment takes the predicated loop.

- **Preconditions:** `STRIX_GLM_PF_WMMA=1` (FAST prefill). Applies to routed MoE groups, the shared expert's last slice and the last tile of a dense call.
- **Exactness evidence:** Bitwise to the glm-pf-wmma-x identity: live fragments keep every operand and the order of their chain; skipped accumulators stay +0 and are never stored. `hip_glm_pf_wmma_tests`: the form with all fragments computed equals the default on every buffer for group sizes 1-64, the 64/65/127/128/129/192/193/255/256/257/1100 edges, uniform classes of 33-112 rows per expert and lognormal routing (MoE 828 checks, dense 480 checks). Pair 8K: logits, state and token hashes equal the previous binary.
- **Off switch:** `STRIX_GLM_PF_WMMA_LIVE_FRAG=0` (computes every fragment, same bits)
- **Measured gain:** Whole MoE call on one node, every expert holding the same number of rows, skip vs all fragments: 33 rows 18.91 vs 21.23 ms (-11 %), 48: -11 %, 65: 29.03 vs 35.48 ms (-18 %), 80: -21 %, 96: -10 %, 112: -4 %. Lognormal routing: 2048 rows 26.80 vs 27.51 ms (-2.6 %), 4096 rows 48.62 vs 50.10 ms (-3.0 %); full tiles are unchanged (all-fragments form equals the previous binary within run noise).
- **Resources:** no kernel gains a register spill; the 128-row gate/up kernel uses 238 VGPR (239 before), occupancy and LDS bytes are unchanged.
- **Implementation / evidence:** [shared core](../src/moe_core/grouped_f16.hpp), [GLM adapter](../src/glm/prefill/glm_pf_wmma_x.hpp), [test](../tests/hip_glm_pf_wmma_tests.hip)

<a id="glm-pf-wmma-shared128"></a>

### FAST shared expert on 128-row slices

**Engine:** `glm` (shared core `moe_core::folded_f16`). **Control:** `STRIX_GLM_PF_WMMA_SHARED128`. **Default:** on wherever the FAST WMMA prefill runs with 128-row tiles.

The shared expert holds every row of the call. Its rows were sliced by 64, so each FP16 weight tile was decoded once per 64
rows; the slices are now 128 rows on the 128-row core (the folded F16 span runs the 128-row tile, the last partial slice the
smallest covering tile), so each tile is decoded once per 128 rows and the LDS fills halve.

- **Preconditions:** `STRIX_GLM_PF_WMMA=1`, 128-row tiles (`STRIX_GLM_PF_WMMA_ROWS=128`, the default).
- **Exactness evidence:** Bitwise to the glm-pf-wmma-x identity: every row keeps its arithmetic; `hip_glm_pf_wmma_tests` arm 7 (64-row slices) equals the default on every buffer (1026 checks, 0 failures); pair 8K logits of both ranks equal with the switch off and on.
- **Off switch:** `STRIX_GLM_PF_WMMA_SHARED128=0` (64-row shared slices, same bits)
- **Measured gain:** Pair FAST 8K, warm (second prefill of the process): 8.606 -> 8.571 s (-0.4 %, two ABAB pairs, 953-957 tok/s); whole MoE call at 2048 rows on one node 26.73 -> 26.54 ms.
- **Resources:** no register spill; LDS of the shared kernels is the 128-row storage of the routed full-tile kernel.

<a id="glm-route-wave"></a>

### GLM router selection: one wave per row

**Engine:** `glm` (shared `moe_core::route_wave_topk`). **Control:** none (exact). **Default:** on.

The top-8 expert selection ran on lane 0 of a 32-thread work-group per row (288 sigmoids and eight 288-wide scans in
series). Each lane now owns nine experts; the eight passes use the shared wave selection on the 32-bit ordered keys
(largest key, ties to the lower expert id), and the sort, the ascending denominator and the weights stay on lane 0.

- **Exactness evidence:** Bitwise: a device stress set of 4096 rows (random, mass ties, signed zeros, infinities, NaN, saturated sigmoids; three bias sets; 1, 7, 32 and 4096 rows) equals the former serial kernel in ids and weights; pair 8K and 32K logits of both ranks equal the previous binary.
- **Measured gain:** route kernel at 4096 rows 1.116 -> 0.033 ms; pair exact 8K warm 12.478 -> 12.366 s (-0.9 %, 3 ABAB pairs), 32K 51.265 -> 51.064 s.

<a id="glm-pf-kda-wmma"></a>

### FAST KDA plain-weight projections on WMMA (glm-pf-kda-wmma-v1)

**Engine:** `glm`. **Control:** `STRIX_GLM_PF_KDA_WMMA`. **Default:** on in FAST prefill (`STRIX_GLM_PF_WMMA=1`); off in exact mode.

The five plain FP16 projections of a KDA layer in the chunked prefill (f_a, g_a and b of the layer input in one
grouped call, then f_b and g_b) run on the shared dense FP16 WMMA core (`src/core/f16_dense_tall.hpp`, GLM adapter
`src/glm/prefill/glm_pf_kda_wmma.hpp`) instead of the exact FP32 fma chains of `dense_rows`. One work-group covers
128 rows x 256 outputs: each wave converts its 16 rows to FP16 in registers (the only in-loop VALU work, 16
conversions per 16 WMMAs) and reads the weight fragments from LDS, where the work-group stages each 64-wide k stage
once. Kernels: 194 / 224 VGPRs, no spills, 36,864 bytes of LDS, occupancy 6. The router and the indexer projections
stay on the exact kernels: they select experts and tokens, where a flip is not a rounding error.

- **Preconditions:** FP16 weights, every width a multiple of 16, input width a multiple of 128; other shapes keep the exact kernels.
- **Exactness:** FAST identity (FP16-rounded activations, WMMA FP32 accumulation); kernel gate: against the FP64 value of the contract rel-L2 <= 8.0e-7, against the exact chains rel-L2 <= 2.3e-4 (297 checks); teacher-forced 3 x 256 positions at 8K against FAST without it: KL 0.0038 / 0.0004 / 0.0004 nats, top-1 98.0 / 100 / 100 %, NLL change -0.006 / +0.001 / +0.002 (chat / code / json); the exact route, or 0 with FAST, keeps the previous bytes.
- **Measured:** Pair FAST prefill 8K 9.25 -> 9.05 s (-2.1 %, 2 ABAB pairs: 9.258 / 9.245 vs 9.034 / 9.073); 32K 37.74 -> 37.13 s (-1.6 %; off 37.705 / 37.771, on 36.990 / 37.280 / 37.105; one run of each arm at 41-43 s discarded as a disturbed run); kernels at 4096 rows: f_a + g_a + b 3.06 -> 1.71 ms, f_b / g_b (8192 outputs) 4.06 -> 2.03 ms.
- **Off switch:** `STRIX_GLM_PF_KDA_WMMA=0` (or exact mode). `=1` forces it; both ranks of a pair must resolve the same value (checked by the startup agreement).

<a id="glm-pf-mla-gemm-heads"></a>

### Exact MLA absorb / out GEMM: heads-mid CTA order (glm-pf-mla-gemm-heads)

**Engine:** `glm`. **Control:** `STRIX_GLM_PF_MLA_GEMM_HEADS`. **Default:** on (exact and FAST routes; same bits).

The per-head MLA GEMMs of a prefill chunk (absorb: q_nope x W_UK -> 512-wide latent query; out: o-bar x W_UV)
read and write `[C][heads][K]` buffers, so the rows of one head sit 32 / 64 KiB apart. With the previous grid
(column tile, row tile, head) every resident CTA worked on the same head: all requests hit the same 1 KiB slice of
each row and camped on a few memory channels. `mla_gemm_rows_v3_kernel` now runs (column tile, head, row tile): the
heads of a row tile are in flight together and the requests spread over the whole row. Placement only: every output
keeps its FP32 chain. Microbenchmark on the same layout (WMMA tile core, C 4096 x 32 heads): rows-then-head 6.8 /
6.4 ms, heads-mid 3.4 / 4.5 ms, head-major strides (no camping) 2.2 / 3.0 ms (absorb / out); head groups of 4, 8
and 16 equal the plain heads-mid order, so weight re-reads are not the limit.

- **Exactness:** bitwise (prefill tests `STRIX_GLM_PF_TEST_ONLY=mla`: 46 checks, v3 == v1 explicit arms and v3 == v2).
- **Measured:** layer bench C 4096, t0 4096 (us/row, exact / FAST arm): absorb 2.38 / 2.21 -> 1.16 / 1.20, out 2.16 / 2.40 -> 2.01 / 2.03.
- **Off switch:** `STRIX_GLM_PF_MLA_GEMM_HEADS=0` restores the rows-then-head order.

<a id="glm-pf-mla-wmma"></a>

### FAST MLA absorb / out GEMMs on the short-K WMMA tile core (glm-pf-mla-wmma-v1)

**Engine:** `glm` + shared cores (`src/core/f16_tile_gemm.hpp`, `src/attn_core/sparse_flash_wmma.hpp` `out_op`). **Control:** `STRIX_GLM_PF_MLA_WMMA`, `STRIX_GLM_PF_MLA_OB16`. **Default:** on with the FAST route (`STRIX_GLM_PF_WMMA=1`); never on the exact route.

The two MLA GEMMs run on a shared FP16 WMMA tile GEMM for short-K strided row batches (GLM adapter
`src/glm/prefill/glm_pf_mla_wmma.hpp`): CTA 128 x 128, 8 waves as 4 x 2 (wave tile 32 x 64, 8 accumulators), K step
32 through one 20 KB LDS stage with next-stage register prefetch (2 CTAs per CU), A converted FP32 -> FP16 (RNE) at
staging, W_UV read as stored (`[n][k]`) and W_UK (`[k][n]`) transposed in LDS (no weight copy), fragments kept as 8
dwords so gfx11 true16 codegen does not re-pack them (that re-pack cost 192 VALU per 16 WMMAs). Heads-mid order as
above. The dense FP16 core (`f16_dense_tall`) was measured slower on these shapes (K 256 / 512: A straight from
global with one-unit lookahead, 36.9 KB LDS = 1 CTA per CU). Softmax, scores and o-bar arithmetic are unchanged.
The absorb writes the bf16 q-tilde image the fused flash core reads (core `Bf16Store`, same bits as #668's v3 image),
and the flash core stores o-bar as the FP16 image the out GEMM would stage (`out_op` hook, core FP16-A input): the
same operand bits from half the bytes on both sides.

- **Exactness:** FAST identity (FP16-rounded activations, FP32 accumulation, one WMMA chain per output ascending in
  k). FAST gate PASS vs FAST without it (prose / code / chat, 1,536 rows): KL 0.0053, top-1 98.2 %, dNLL -0.0002; vs
  exact: KL 0.0048, top-1 97.5 %, dNLL -0.0045 (FAST without it: 0.0052 / 97.2 % / -0.0043). Both images are
  bitwise (tests: image == to_bf16(sums), FP16-A == FP32-A; layer bench 23 == 21). Kernel gate: contract in double rel-L2 8.0e-7 (K 256) / 1.6e-6 (K 512), drift vs FP32 inputs 2.1e-4 (56 checks).
- **Measured:** layer bench C 4096 us/row, FAST arm with the q-tilde image (absorb / o-bar / out): 0.876 / 6.436 /
  1.859 -> 0.617 / 6.362 / 0.959 (-5.0 ms per call, 22 calls per rank at 8K); o-bar image alone -0.69 ms per call.
  - **Pair (8K FAST, 3 strict ABAB pairs, before the two images):** warm 8.504 -> 8.399 s (963 -> 975 tok/s), cold
  9.847 -> 9.489 s, against FAST without it. Rebased ABAB with both images: pending. Component image checks and layer timings do not qualify
    the complete current-head workload or establish its performance/fidelity gates.
- **Off switch:** `STRIX_GLM_PF_MLA_WMMA=0` (exact FP32 GEMMs inside FAST), `STRIX_GLM_PF_MLA_OB16` default off (opt-in `=1`: FP16 o-bar image, not bitwise at C 4096, no e2e gain); both
  ranks of a pair must resolve the same value (startup agreement bit). Restart after changing these controls or
  `STRIX_GLM_PF_MLA_GEMM_HEADS`; values are cached after application defaults, shared by receipts and dispatch.

<a id="f16-dense-epilogue-tail"></a>

### Dense FP16 core: store policy, sized remainder launch, idle-wave skip (f16-dense-epilogue-tail)

**Engine:** shared core (`src/core/f16_dense_tall.hpp`); users: vision encoder linears, GLM FAST KDA projections.
**Controls:** `STRIX_F16_DENSE_TAIL`, `STRIX_VISION_GEMM_EPILOGUE`. **Default:** both on (bit-identical to off).

Three changes to the shared dense FP16 WMMA core, built once and adopted by both users:

1. **Store policy.** The core takes a `Store` (default `RawStore`: `y[r][c] = sum`). An adapter's policy applies its
   epilogue in the same store. The vision GEMM uses it to finish the linear in place ((high + low) * scale + bias,
   + residual, non-finite report), so the separate sum and affine kernels are no longer launched. Same operations in
   the same order, no FMA contraction: the bytes do not change.
2. **Sized remainder launch.** Outputs beyond the 16-tile columns used to run in 4-tile columns with the full
   36,864-byte LDS block. LDS is now `Storage<TC>` (2,304 bytes per column tile) and `plan(tiles, rows)` picks 1-, 2-
   or 4-tile columns from the measured rule: remainder of 1-2 tiles -> 1-tile columns; up to 256 rows -> 2-tile
   columns; above that 2-tile columns up to 5 tiles and 4-tile columns from 6. An 8-tile width is not offered: it
   compiles to 256 VGPRs with 120+ spills.
3. **Idle-wave skip.** A row wave with no live row keeps its staging and barrier duties. After the initial row-0
   fragment load, it skips subsequent row loads and all WMMAs.

| kernel | VGPRs | spills | occupancy | LDS bytes | WMMAs |
|---|---|---|---|---|---|
| 16-tile, before | 192 | 0 | 6 | 36,864 | 128 |
| 4-tile, before | 224 | 0 | 6 | 36,864 | 32 |
| 16-tile | 193 | 0 | 6 | 36,864 | 128 |
| 4-tile | 249 | 0 | 5 | 9,216 | 32 |
| 2-tile | 193 | 0 | 7 | 4,608 | 16 |
| 1-tile | 153 | 0 | 9 | 2,304 | 8 |

- **Preconditions:** none beyond the core's own (FP16 weights, widths multiples of 16).
- **Exactness checks:** The core fixture compares 25 shapes and all 15 remainders, every column width and skip on/off, against an independent CPU reference using exactly representable bounded inputs, with live-write and padding checks. This does not establish general equivalence to the previous header. Vision tail linears compare all output bytes to a separately saved OFF arm: run `strix-vision-encoder-hip-tests --bench-save-reference linear-off.bin` with both switches OFF, then restart with the desired switches and run `--bench linear-off.bin`. Numeric-error reporting and large-tower repeatability are mandatory. The revised gates still require native execution. Earlier reported vision (6 towers) and GLM KDA (66 cases) before/after/OFF hashes are historical evidence, not results of these revised gates.
- **Performance scope:** The tail heuristic is measured at input width 1024. Performance at other admitted widths remains unmeasured; this is not a numerical-divergence finding.
- **Measured (kernel, input width 1024, ms per call):** 129 x 272: 0.0675 -> 0.0636; 129 x 16: 0.0147 -> 0.0091; 129 x 208: 0.0157 -> 0.0123; 1 x 16: 0.0141 -> 0.0065; 1024 x 48: 0.0219 -> 0.0201; shapes with no remainder (n = 1024) and 1024 x 208 are unchanged (+-1 %).
- **Measured (forward):** 32-layer width-1024 encoder tower, 1,521 rows (every width a multiple of 256, so no remainder launch): median 110.85 / 110.89 -> 110.83 / 110.66 ms (2 ABAB pairs, parity; mean GPU clock 1.12 GHz in both arms, about 124 M GPU clocks per forward). The fused epilogue removes the sum and affine launches without a measurable time change at this size; the store mode is selected once per wave (a per-element mode test cost 5 % of this forward).
- **Off switch:** `STRIX_F16_DENSE_TAIL=0` (4-tile remainder, no skip), `STRIX_VISION_GEMM_EPILOGUE=0` (GEMM + sum + affine kernels).

<a id="glm-pf-attn-wmma"></a>

### FAST fused MLA/DSA attention core (glm-pf-attn-wmma)

**Engine:** `glm`. **Control:** `STRIX_GLM_PF_ATTN_WMMA`. **Default:** on in FAST prefill (`STRIX_GLM_PF_WMMA=1`); off in exact mode.

The prefill MLA/DSA attention (scores, softmax, o-bar over each row's DSA top-k list) runs as one flash kernel on the
shared sparse core (`src/attn_core/sparse_flash_wmma.hpp`, helpers in `src/attn_core/flash_tile.hpp`) instead of the
exact scores / softmax / o-bar kernels: one work-group per row, 8 waves = 2 head tiles x 4 latent quarters, bf16
WMMA for both products, FP32 online softmax (exp2, operand-rounded probabilities in the sum), no score matrix in
memory. The absorb and out GEMMs stay on the exact v3 kernels (an f16 WMMA version measured slower and was removed).
`STRIX_GLM_PF_ATTN_WMMA_T=32` selects 32-key blocks (default 16).

- **Preconditions:** 32 MLA heads per rank (TP2); other head counts keep the exact kernels.
- **Automatic selection:** follows the FAST prefill switch: unset means on with `STRIX_GLM_PF_WMMA=1` (including `strix-glm5-rank --profile fast`) and off without it, so exact mode keeps its bytes.
- **Fallback notice:** each rank prints `prefill identity glm-pf-attn-wmma FAST (... T 16, calls N)` only when the fused core ran. Two ranks: the switch is part of the startup agreement (bit 14); modes without the decode handshake refuse it.
- **Exactness evidence:** FAST identity. Synthetic: fused vs FP64 row/head rel-L2 mean 1.8e-3, worst 2.7e-3 (GLM shape and MiniMax MSA shape, hip_attn_core_sparse_tests); layer bench o-bar / MLA output vs exact rel-L2 1.9e-3 (cos 0.999998). Pair 8K, exact mode: logits equal the anchors on both ranks (`032dde66` / `4c0cb0a3`); FAST with `STRIX_GLM_PF_ATTN_WMMA=0` equals the previous FAST logits (`6f8f5af9` / `07df33f4`). Pair, against FAST without the core: prefill-logits KL 7.8e-4 nats (8K) and below 1e-5 (32K), 8 same-context decode steps mean KL 1.3e-3 (max 6.6e-3), top-1 8/8, greedy equal over 8 tokens. Teacher-forced 3 prompts x 256 positions: pending.
- **Off switch:** STRIX_GLM_PF_ATTN_WMMA=0 (or exact mode)
- **Measured gain:** Layer bench (C 2048 rows, gfx1151): scores+softmax+o-bar 17.3 -> 6.7 us/row at the 8K position, 22.9 -> 7.2 at 32K (2.6x / 3.2x); MLA total 21.3 -> 11.2 / 27.3 -> 11.4 us/row. Pair FAST, fresh process per arm: 8K prefill 10.600 -> 9.695 s (-0.905 s, -8.5 %, 2 ABAB pairs, with the removed WMMA GEMM); 32K 44.30 -> 40.26 s (-4.03 s, -9.1 %; one F / core / F set: 43.54, 40.26, 45.05 s). FAST_I4 not measured.
- **Implementation / evidence:** [core](../src/attn_core/sparse_flash_wmma.hpp), [helpers](../src/attn_core/flash_tile.hpp), [GLM policy](../src/glm/prefill/glm_prefill.hip), [test](../tests/hip_attn_core_sparse_tests.hip), [bench](../tests/hip_glm_pf_layer_bench.hip)

<a id="glm-pf-mla-qt16"></a>

### FAST fused attention core reads q-tilde as a bf16 image

**Engine:** `glm` (shared core `attn_core::sparse`). **Control:** `STRIX_GLM_PF_MLA_QT16`. **Default:** on wherever the FAST fused MLA core runs with the v3 absorb GEMM.

The fused core rounded each FP32 q-tilde value to bf16 when it loaded its query fragments, so the absorb GEMM wrote
4 bytes per value that the core read back only to round. The absorb GEMM now keeps its FP32 chains and stores the
rounded value itself (`tile::to_bf16`, the core's own rounding), and the core loads those operand bits through the
shared core's optional `query_op` policy hook with no conversion: half the q-tilde bytes written and read (268 MB per
4096-row launch), and the core's query prologue loses its rounding code (2,722 -> 798 instructions in the kernel,
main loop unchanged). The out GEMM still reads FP32 o-bar.

- **Preconditions:** `STRIX_GLM_PF_WMMA=1` with the fused core, 32 heads per rank, absorb GEMM v3 (the default); other GEMM versions keep FP32 q-tilde.
- **Exactness evidence:** Bitwise to the glm-pf-attn-wmma identity. `hip_glm_prefill_tests` (`STRIX_GLM_PF_TEST_ONLY=mla`): o-bar, MLA output and guard regions equal for T 32 and T 16, finite and NaN/Inf latents; layer bench arm 23 equals arm 21; pair 8K logits of both ranks equal in every A/B run.
- **Off switch:** `STRIX_GLM_PF_MLA_QT16=0` (FP32 q-tilde, same bits)
- **Measured gain:** Pair FAST 8K, warm (second prefill of the process): 8.617 -> 8.524 s median (-99 ms, three ABAB pairs -196 / -50 / -99 ms), 951 -> 961 tok/s, GPU clocks per token 2894k -> 2845k. Layer bench (C 4096, one node): absorb 9.52 -> 7.37 ms, fused core 27.74 -> 26.37 ms per launch. Cold first prefills follow the KFD eviction time of the run, not the switch.
- **Resources:** no spill; fused core 256 VGPR and absorb 128 VGPR as before; same scratch buffer (the image uses half of it).
- **Implementation / evidence:** [hook](../src/attn_core/sparse_flash_wmma.hpp), [GLM absorb + policy](../src/glm/prefill/glm_prefill.hip), [test](../tests/hip_glm_prefill_tests.hip), [bench](../tests/hip_glm_pf_layer_bench.hip), [pair A/B kit](../scripts/bench/glm/prefill-pair.sh) (arms `--profile fast` with and without `STRIX_GLM_PF_MLA_QT16=0`)

<a id="ds41-pf-flash-q16"></a>

### DS41 FAST flash reads q as a bf16 image after RoPE

**Engine:** `deepseek41` (shared cores `core::f16_dense_tall::q8a8` image store, `attn_core::sparse` query_op). **Control:** `STRIX_DS41_FAST_ATTN_Q16`. **Default:** on in ds41-attn-bf16flash-v1 layers when q_b runs on dense-q8a8-f16-v1.

The q_b epilogue applies the flash prologue's own RoPE (`rope_pair`, dims 448..511) and rounding (`tile::to_bf16`) and stores the bf16 image in q's memory; the flash core loads it through `query_op` with no FP32 prologue. Other q_b forms keep FP32 q.

- **Exactness evidence:** Bitwise. `strix-hip-ds41-fast-dense-tests` image vs prologue 0 differing values (10 shapes); pair 11,594 logits fnv equal in all 12 processes (both ranks, both arms).
- **Off switch:** `STRIX_DS41_FAST_ATTN_Q16=0` (FP32 q, same bits)
- **Measured gain:** q_b 2048 x 1024 x 8192: 1.505 -> 1.352 ms. Pair 11,594 warm, strict ABAB 3 pairs: d +15 / +30 / -29 ms (no wall gain beyond noise).
- **Implementation / evidence:** [image store](../src/core/f16_dense_q8a8.hpp), [q_b](../src/hip_ds41_layer.hip), [policy](../src/hip_ds41_attention_flash.inl), [test](../tests/hip_ds41_fast_dense_tests.hip)

<a id="ds41-fast-d1-band"></a>

### DS41 prefill: D1 composition (FAST) and bounded decoder replay R=512 (FAST, 8K) by band receipt

**Engine:** `deepseek41` (shared `bind_band_receipts` in `include/strix/engine_profile.hpp`). **Control:** profile rows `d1_prefill` and `decoder_replay` (`--profile fast|turbo`; the implicit model preset is FAST). **Default:** D1 in FAST and TURBO, per request, for prompts of 4,096-8,192 and 8,193-32,768 tokens on gfx1151; R=512 in FAST and TURBO, 8,128-8,192. `STRIX_DS41_DECODER_REPLAY` remains the explicit replay control.

Startup exports the previous prefill route. Each request resolves the profile again with its own execution key (backend, device product, priced workload, row split, cone, head rows, window, lanes, MoE chunk). The two band rows of each lever bind to that run's own reference, so the D1 composition (BF16 flash attention, FP16 dense, relaxed MoE with FP16 down, FP16 Engram and shared expert) and, on top of it from 8,128 through 8,192 tokens, the bounded decoder replay R=512 run only inside their measured bands. Both ranks exchange the request fingerprint; either rank declining keeps the previous route on both.

- **Exactness evidence:** Bit-changing. Held-out gate v2 re-score (window set `tools/strix-gate/heldout/v1`: prose en / es, code, chat; reference-only pre-filter dropped 2 of 15 windows at 8,128 and 2 at 32,768; no null floor; 13 windows / 819 rows per class): D1 final PASS at 8,128 (KL 0.0105, top-1 0.961, dNLL +0.0003 se 0.0064, route flips 1.07 x null) and 32,768 (KL 0.0142, top-1 0.965, dNLL -0.0024 se 0.0090, flips 1.06 x null); pooled 1,638 rows PASS. R=256 (explicit only): FAST FAIL at 8,128 (KL 0.0122, top-1 0.961, dNLL +0.0122 se 0.0080 > +0.01) and 32,768 (KL 0.0200, top-1 0.961, dNLL +0.0225 se 0.0111; windows en32-a +0.117 and chat32-b +0.126 fail); Original TURBO bar: PASS at 8,128, FAIL at 32,768 (the same two windows). The former 28-window receipt (D1 KL 0.0093, D1R KL 0.0101, both PASS) is superseded: 7 of its windows were greedy (rule R3). D1 + R=512 (ds_replay 2026-11-27, same windows, binary and gate; exact / null hashes equal to gate_r's): FAST PASS at 8,128 (KL 0.0104, top-1 0.970, dNLL +0.0010 se 0.0067, flips 0.42 x null); 32,768 not yet scored (11 of 13 windows: mean dNLL +0.0104, null +0.0026), so no replay row there. R=256 fails by design, not by a bug: the key floor truncates the window of the first 127 rows above the cut in each of the 20 decoder layers and the error grows layer by layer (pieces, pair seam, drafter seed and the tail start were checked; bad windows en32-a / chat32-b: R256 +0.117 / +0.126, R512 +0.067 / +0.043, R1024 +0.0085 / +0.032, damage on rows the null also moves: not detectable before the pass). R=1,024 passes at 8,128 (dNLL -0.0043) but its speed over D1 is within the ladder noise (20,480 flat decoder row-layers against the 24,150-row exact cone); R=2,048 flat is slower than D1. The bounded run computes every decoder row from the cut: the exact cone clamped to the cut is not bit-equal under the FAST set (last head rows differ, KL 5e-5). Deferred serve pieces, snapshot points and group passes take the exact plan.
- **Off switch:** `--profile exact`, or any explicit `STRIX_DS41_FAST_PREFILL` / `STRIX_DS41_DECODER_REPLAY` value.
- **Measured gain:** Pair CLI, 8,192 tokens: EXACT 1,128.5, D1 1,614 / 1,647, D1 + R512 (FAST) 1,773.4 tok/s (warm run; D1 + R256 the same hour 1,832.9, earlier 1,855). 32,768 tokens: EXACT 1,257.2, D1 (FAST, TURBO) 1,808.6, D1 + R256 (explicit only) 1,981 tok/s. FAST keeps x1.077 over D1 at 8K and gives up 4.4 % against R256's receipt (8.7 % at 32K until a replay row binds there). Measured before integration; the integrated build needs its device check.
- The HTTP server and `strix run` use the same paired admission as the pair CLI. Automatic capacity tries the full band when memory permits. With a single live text prompt, ordinary D1 can capture aligned checkpoints and restore a matching D1 prefix from RAM or disk. The complete prompt length selects the band. The DSpark seed widens the decoder cone when replay is absent. Bounded replay is restricted to fresh runs without retained interior checkpoints. See [production defaults](models/deepseek-v4.1/production-defaults.md) for exclusions, restore semantics and the pending serving checks. The existing timing receipts cover the pair CLI.
- **Band edges:** the receipts are pair-CLI runs; timed points are 8,128 / 8,192 and 32,768 tokens. D1 alone at the lower edges (quality runner, no row split, no cone, head 64, two runs with equal hashes): 4,096 EXACT 9.84 / 9.01 s, D1 7.55 / 7.56 s (x1.19-1.30); 8,193 EXACT 17.81 / 17.68 s, D1 14.61 / 14.58 s (x1.21); D1 + R=256 at 4,096: 4.24 / 4.23 s. D1 + R=512 was timed at 8,128 (quality runner) and 8,192 (pair CLI). Its nominal 4,096 edge is untimed (EDGE-TIMING PENDING), so the default starts at 8,128. Earlier pair-CLI ABBA of D1 + R=256 vs EXACT: 4,096 x1.60 (4,089 -> 2,557 ms), 6,000 x1.57, 8,193 x1.58 (7,172 -> 4,537 ms), 16,384 x1.55.
- **Engines:** DeepSeek V4.1 Flash bound. Qwen3.8 Flash Next, Qwen3.8-27B and Hy4 Flash use the same band mechanism for their own rows. Inkling 2 Mini, GLM-5.3 Flash, MiniMax M3.1 Flash and Nemotron 3.5 Bolt E4B have no DeepSeek prefill composition. Same class of serve-vs-CLI gap (a serve-only option or piece plan that leaves the CLI's measured route), to check per engine: Qwen HIP serve (1024-row cache checkpoints and T8192 pieces against the CLI's whole-prompt FAST rows), Hy4 Flash (served `prompt_rows` against the FAST row qualified at <= 4K), GLM-5.3 Flash pair (band rows that need MemAvailable for auto max-rows 8192; a server holding more memory can fall out of them), MiniMax M3.1 Flash pair (serve default transport usb4gpu vs CLI usb4-auto, a parity exception never measured on the same transport), Gemma 4 (server sizes the EXL3 core for 8 streams, CLI for 1). Inkling 2 Mini served chunks were aligned with the CLI earlier (shared served chunk ladder).
- **Implementation / evidence:** [rows](../include/strix/deepseek41_pair_profile_table.hpp), [execution key](../src/deepseek41_pair_defaults.cpp), [paired admission](../src/hip_deepseek41_prefill.hip), [tests](../tests/deepseek41_pair_defaults_tests.cpp)

<a id="serve-bench-prompt-ids"></a>

### Fixed token IDs for HTTP band measurements

**Engine:** shared benchmark client. **Control:** `tools/serve_bench.py --prompt-ids-file FILE`. Pass a JSON array of token IDs to a completions endpoint. Repeat the option to cycle through fixtures. The host test checks that 2,048- and 8,192-token fixtures reach the request boundary with every ID intact.

- **Use:** Measure the same prompt IDs at a band edge on the CLI and over HTTP. This option changes the benchmark input. Engine admission and serving defaults are unchanged.
- **Engines:** DeepSeek V4.1 Flash is the initial measurement target. Any binding with a token-array completions endpoint can use the same client.

<a id="mm-pf-msa-q16"></a>

### MiniMax MSA FAST flash reads q as a bf16 image after norm + RoPE

**Engine:** `minimax` (shared core `attn_core::sparse` key-split query_op / query_op_lo). **Control:** `STRIX_MM_PF_MSA_Q16`. **Default:** on in mode 11 / 12 layers when q comes from the v4 dense core (1024+ rows).

The q finish (`dense_finish_kernel`) moves each head row to the prologue's lane layout, runs the same `msa::norm_rope_lane` (one definition, `msa_norm_rope.hpp`) and stores `pack2<bf16>` (mode 12 also the lo terms) in q's memory; the key-split core loads it through `query_op`. Rows below 1024 use the library GEMM (no epilogue) and keep FP32 q.

- **Exactness evidence:** Bitwise. `strix-hip-mmx-moe-bench --tests test_prefill_dense`: q image and lo equal to the prologue at T 9..4096 and band 4; pair 8K state and final-rows fnv equal in all 6 runs.
- **Off switch:** `STRIX_MM_PF_MSA_Q16=0` (FP32 q, same bits)
- **Measured gain:** pair 8K warm, strict ABAB 3 pairs: d -1.87 / -1.10 / -0.50 s; larger than the byte saving explains (directional, being traced).
- **Implementation / evidence:** [hook](../src/attn_core/sparse_flash_keysplit.hpp), [q finish](../src/minimax/moe/mmx_prefill.hip), [policy](../src/minimax/attn/msa_flash_policy.hpp), [test](../tests/hip_mmx_moe_bench.hip)

<a id="mm-pf-msa-flash"></a>

### FAST key-split MSA attention core (mm-pf-msa-flash)

**Engine:** `minimax`. **Control:** `STRIX_MM_PF_MSA_FLASH` (0 | 1 | 2), `STRIX_MM_PF_MSA_FLASH_LAYERS`. **Default:** off (opt-in FAST identity); when on, layers 40-59.

The prefill MSA attention of a (row, KV group) - 16 query heads over the row's selected 128-key blocks - runs as one
flash kernel on the shared key-split core (`src/attn_core/sparse_flash_keysplit.hpp`) instead of the exact in-block
kernel (mode 10): one work-group = 4 waves, each wave owns every fourth 16-key tile and runs a complete flash step on
it (bf16 WMMA QK straight from the key rows, FP32 online softmax inside the wave, bf16 WMMA PV from a wave-private
transposed value tile), with no barrier in the key loop; the four per-wave states are merged once per row. Selection,
block lists and the K/V caches are the exact path's. Value 1 rounds queries and probabilities to bf16 (16 WMMA per
tile); value 2 carries both as two bf16 terms, hi + lo (32 WMMA per tile, operand rounding max(2^-16 |x|, h) instead of
max(2^-8 |x|, h); bounds by format and range in `src/attn_core/two_term_model.hpp`).

- **Preconditions:** prefill windows of more than 8 rows with the in-block MSA mode active (`STRIX_MM_PF_MSA_REWORK` not 0); other windows keep the exact kernel.
- **Automatic selection:** per layer when enabled: layers 40-59 use the flash core, the others the exact kernel. `STRIX_MM_PF_MSA_FLASH_LAYERS` (layer-set grammar, e.g. `30-59`) changes the layers. Unset, every layer keeps the exact kernel, so exact mode keeps its bytes. It is not a default of the FAST_I4 format: there the same layer set changes the output more than the gate allows (see evidence).
- **Why per layer:** the kernel is accurate (see evidence), but any non-identical attention output changes the top-16 block selection of some later rows, and that divergence grows with the number of layers downstream. On 8K prompts the full depth fails the FAST gate with either operand form, layers 20-59 fail, layers 40-59 pass with both forms on the EXL3 format. With the FAST_I4 format the INT4 MoE layers (38-59) amplify the same change: layers 40-59, 50-59 and 55-59 all fail against the FAST_I4 run.
- **Fallback notice:** each rank prints `prefill identity mm-pf-msa-flash FAST (..., N-term operands, L layers)` when it is on.
- **Exactness evidence:** FAST identity. Device unit (flash vs exact in-block kernel, same caches and selections, dense rows, dense/sparse boundary, sparse rows, masked last block, single-tile rows): row/head rel-L2 max 2.4e-3 (value 1), 4.2e-6 (value 2); all-equal scores 1e-7; one dominant key 8.6e-3 / 1.3e-5. Pair 8K chat prose / code / data, last 256 rows each, both ranks, against the exact run (pooled KL <= 0.02, top-1 >= 93 %, dNLL <= 0.01): value 2 on layer 59 only KL 0.00000, top-1 100 %; layers 40-59 KL 0.0013, top-1 99.7 %, dNLL -0.003 (pass; value 1 on the same layers: KL 0.0012, top-1 99.7 %, dNLL +0.0004, pass); layers 20-59 KL 0.110 (fail); all layers KL 0.589 (value 2) / 0.697 (value 1) (fail). FAST_I4 format, value 1, against the FAST_I4 run: layers 40-59 KL 0.079, top-1 92.7 % (fail); layers 50-59 KL 0.046, top-1 94.5 %, dNLL +0.039 (fail); layers 55-59 KL 0.011, top-1 96.6 %, dNLL +0.013 (fail on dNLL); against the exact run the 40-59 arm is KL 0.084, top-1 92.1 % where FAST_I4 alone is KL 0.099, top-1 90.6 % (same 8K prompts).
- **Off switch:** STRIX_MM_PF_MSA_FLASH=0 (or exact mode)
- **Measured gain:** Device unit, 4,096 rows at the 8K position, whole prefill attention call (prep + index + selection + attend), all layers on the flash core: 33.9 -> 16.6 ms (value 1), 23.0 ms (value 2). Pair, FAST_I4 format, layers 40-59, one fresh process per arm, both orders (state hashes repeat per arm): 8K TTFT 12.289 / 12.281 s -> 11.703 / 11.637 s (value 1, -5.0 %), 11.865 / 11.819 s (value 2, -3.6 %); 32K 49.867 / 49.927 s -> 46.270 / 47.440 s (value 1, -6.1 %). Resources (gfx1151): value 1 206 VGPR, 5 waves per SIMD, 25,088 B LDS; value 2 219 VGPR, 4 waves, 29,184 B; no spills, no barrier in the key loop.
- **Implementation / evidence:** [core](../src/attn_core/sparse_flash_keysplit.hpp), [softmax step](../src/attn_core/online_softmax.hpp), [MiniMax policy](../src/minimax/attn/msa_flash_policy.hpp), [launch](../src/minimax/attn/msa_fused.hip), [test](../tools/bench/minimax/msa_fused_tests.hip)

<a id="glm-serve-g2"></a>

### Server batched MTP verify

**Engine:** `glm`. **Control:** `STRIX_GLM_SERVE_G2`. **Default:** on (with MTP).

In `strix-glm5-serve`, one request in flight decodes through the engine's exact single-slot MTP self-speculation; with
more than one request decoding, every decoding slot's window (anchor + adaptive drafts) is verified in ONE multi-slot
call of at most 8 rows (`Engine::verify_multi`, a FastAttn KDA verify of several slots' windows, per-slot MTP hidden
rows), and each slot commits its accepted rows. When the windows no longer fit (five or more streams) the server hands
over to batched plain steps.

- **Preconditions:** `strix-glm5-serve` with MTP on and an attention seam with multi-slot verify (reported at startup).
- **Automatic selection:** On unless switched off; off when the attention seam verifies one slot per call.
- **Fallback notice:** Startup says when multi-slot verify is unavailable.
- **Exactness evidence:** `--selftest 8` on the pair: every stream's tokens equal the same prompt run alone (C=1 plain reference) at C2 / C4 / C6 / C8; multi-slot verify windows bitwise equal single-slot verify calls (device test).
- **Off switch:** STRIX_GLM_SERVE_G2=0 (batched plain steps); STRIX_GLM_SERVE_MTP=0 turns off MTP at every C
- **Measured gain:** `--selftest 8` (8 built-in short chat prompts in the GLM chat template, 22-59 prompt tokens (mean ~33), up to 128 greedy tokens each, barrier start, prefix cache off), steady-state aggregate decode, G2 on (off): C2 53.03 (37.83) tok/s (+40 %), C4 59.88 (53.64) (+12 %), C6 62.50 (62.44), C8 69.48 (69.37) (handed over); C1 39.97 tok/s through MTP vs 25.30 plain
- **Implementation / evidence:** [server](../apps/glm_serve_main.cpp), [lead loop](../src/glm/serve/glm_serve_lead.hpp)

<a id="glm-serve-sampled-mtp"></a>

### Server MTP for sampled requests

**Engine:** `glm`. **Control:** `STRIX_GLM_SERVE_SAMPLED_MTP` = `0` | `coupled` | `rejection` (lever row `serve_sampled_mtp` of the pair profile table, resolved and admitted by the shared profile resolution for the command line and the server; receipt line `effective serve-sampled-mtp=`, route identities `glm-sampled-mtp-coupled-v1` / `glm-sampled-mtp-rejection-v1`; the rank command line decodes greedy and reports it inapplicable). **Default:** `coupled` (builtin, `resolve_sampled_mtp` in `src/glm/load/glm_rank_defaults.hpp`; coupled keeps plain sampling's tokens); `rejection` is an explicit FAST / TURBO option; `0` turns it off.

With the row set to `coupled`, a sampled request (`temperature > 0`, identity `sampling-v1`) in `strix-glm5-serve` decodes through
the single-request MTP route instead of plain steps. After each verify, rank 1 sends its vocabulary half of every
row rank 0 reaches; rank 0 decides the rows in order with the request's sampler under coupled acceptance (a row is
sampled as without a draft, with the uniform of its absolute position; the draft is accepted when it equals that
token), then sends the decided tokens and the number of accepted drafts back, and both ranks commit exactly the
accepted drafts plus the token of the first row that did not accept, then catch up the drafter from them
([shared window decision](../include/strix/serve/pair_sampling.hpp) `decide_pair_window`; the commit never compares
tokens with drafts, since a rejected row can keep a token equal to its draft). Both ranks pass the window's row budget
and rank 1 refuses a request for a row past it. Below temperature 0.7 (the shared argmax gate) drafts are the
drafter's greedy tokens; from 0.7 up each draft is drawn from the drafter's full row with the uniform of the position
it proposes (`pick_pair_draft`), so a drafter close to the target proposes the very token the row will sample. A
sampled first token re-seeds the drafter from the prompt's last row (`mtp_enter`). `STRIX_GLM_SERVE_SAMPLED_MTP=rejection`
selects speculative rejection sampling instead (drafts always drawn from the drafter rows, the shared lookup arbiter is
off for those requests): exact in distribution, but the tokens of a seed then depend on the drafts, so only
`--profile fast` or `turbo` admits it (the resolution names it as an engine override; the default and quality profiles
refuse it at startup).

- **Preconditions:** `strix-glm5-serve` with MTP on and sampling available (both ranks vote for it in the hello); one sampled request decoding (C1).
- **Automatic selection:** coupled when unset; batched MTP verify (G2) never takes a sampled request (with one decoding, the server uses batched plain steps).
- **Fallback notice:** every sampled response carries `sampling_receipt`: its acceptance rule (`coupled` / `rejection`), drafted rows accepted and rejected (both zero when it decoded by plain steps) and drafts drawn from the drafter rows. The startup line `serve sampled-mtp=off|coupled|rejection` states the resolved route.
- **Exactness evidence (this tree, host):** host fake pair: three sampled requests x 40 tokens equal plain sampling of the same seeds, with greedy drafts (T 0.5), with drafts drawn from the drafter rows (T 0.9), with a rejection forced at row 0 of every window (its token equals the draft), and beside a greedy request with G2 on; rejection completes with accepted and rejected rows (not token-compared by design). Shared tests: coupled windows equal plain sampling on both ranks with the accepted count agreed, a same-token rejection accepts no draft, cut windows send no extra rows, the follower refuses a row past the budget, rejection windows equal `decide_rows`, drafts picked across the pair equal the sampler's own draft. Pair gates of this tree (seeded tokens and committed-row logits / state against plain sampling, forced rejection, batch handover, prefix restore, stops; rejection through an acceptance / state oracle and a distribution gate): pending.
- **Timing:** not measured on this tree; published with its pair gates.
- **Off switch:** unset or `STRIX_GLM_SERVE_SAMPLED_MTP=0` (plain steps); a set `STRIX_MTP_SAMPLED_ACCEPT` must name the row's rule; `STRIX_GLM_SERVE_MTP=0` turns off MTP for every request
- **Draft counters:** on the GLM pair server `strix.mtp_cycles`, `strix.mtp_accepted` and `strix.mtp_proposed` in responses read 0 for every request, greedy and sampled, while MTP runs. Sampled requests report their drafts in `strix.sampling_receipt` (`drafts`, `accepted`, `rejected`); greedy requests report none in the response. Every request's counts are on rank 0's stderr as one `strix-spec-stats` line.
- **Implementation / evidence:** [lead loop](../src/glm/serve/glm_serve_lead.hpp), [server adapter](../apps/glm_serve_main.cpp), [decoder hook](../src/glm/spec/glm_spec_run.cpp), [tests](../tests/glm_serve_cpu_tests.cpp)

<a id="glm-serve-prefill-chunk"></a>

### Server decode-first chunked prefill

**Engine:** `glm`. **Control:** `--prefill-chunk`. **Default:** 512.

While requests decode, the server prefills a new prompt one N-token chunk per decode step, so running streams keep
producing tokens; with nothing decoding the prompt is prefilled whole in one call (a lone request pays nothing).
`--prefill-chunk-mtp 0` keeps MTP-bootstrap prompts whole.

- **Preconditions:** `strix-glm5-serve`; exact chunked prefill.
- **Automatic selection:** Adaptive: chunked only while another request decodes.
- **Fallback notice:** None.
- **Exactness evidence:** Every stream's tokens equal the same prompt run alone (self-test interleave levels).
- **Off switch:** --prefill-chunk 0 (always whole)
- **Measured gain:** 4 prompts of ~1,830 tokens arriving every 16 decode rounds into 4 running streams, 128 generated tokens each, cache off: longest decode stall of running streams across another prompt's prefill 6.65 -> 2.67 s (-60 %)
- **Implementation / evidence:** [server](../apps/glm_serve_main.cpp), [lead loop](../src/glm/serve/glm_serve_lead.hpp)

<a id="glm-serve-prefix-cache"></a>

### Server prompt-prefix state cache

**Engine:** `glm`. **Control:** `--prefix-cache-gib`. **Default:** 4 (GiB per rank).

Both ranks keep a host-RAM LRU of slot snapshots (KDA state, DSA latent and indexer rows up to the prompt
frontier, MTP cache) keyed by the full prompt token ids; with MTP the key is the prompt plus its first greedy
token. A request whose prompt extends a stored key restores the longest one and prefills only the suffix
through the usual chunk scheduler. `strix.prefix_cache` reports `hit_tokens`, `prefill_tokens` and `restore_ms`.

- **Preconditions:** `strix-glm5-serve`; the same budget on both ranks (unequal budgets are refused at the handshake).
- **Automatic selection:** A store commits only when both ranks snapshot the same bytes and each rank's MemAvailable covers the snapshot plus the load admission's RAM margin (8 GiB, STRIX_GLM_MEM_MARGIN_GIB); a miss or a refused store prefills the whole prompt.
- **Fallback notice:** None.
- **Exactness evidence:** Turn-2 tokens equal the same request replayed after clearing the cache (8/8 long, 16/16 short prompts), alone and batched, on both ranks; MTP prefix restore equals a cold run (`--selftest N --selftest-prefix`).
- **Off switch:** --prefix-cache-gib 0
- **Measured gain:** Two-turn conversations, first turn ~4,100 tokens, turn 2 adds 53 (4,120-token prompt, 4,067 restored): turn-2 admit-to-ready 8.57-8.98 -> 0.82-0.89 s (459-481 -> 4,629-5,024 tok/s, ~10x); restore 9-11 ms
- **Implementation / evidence:** [cache](../src/glm/serve/glm_serve_prefix_cache.hpp), [lead loop](../src/glm/serve/glm_serve_lead.hpp)

<a id="glm-rtx-prefill-clean-evict"></a>

### RTX prefill clean eviction

**Engine:** `glm-rtx`. **Control:** `--prefill-clean-evict`. **Default:** ON.

During a three-tier prefill through the tierstream cache, a decode resident displaced while no pinned block is free
goes back to the unit file (which holds its bytes) instead of being copied to pinned memory and pushing a pinned unit
out to the file, which the same prefill would read again. Decode keeps the open's `--tier-clean-evict` setting.

- **Preconditions:** `glm_native_service` three-tier open (unit file tier) with prefill through the cache; with a free pinned block the unit is still written back.
- **Automatic selection:** On for the prefill only; the open's setting is restored before decode.
- **Fallback notice:** None; two-tier plans have no file tier and nothing changes.
- **Exactness evidence:** Prefill state, tokens and logits bitwise equal on and off; 16 TTFT repeats bitwise equal across four alternating loads.
- **Off switch:** --prefill-clean-evict 0
- **Measured gain:** Full card, `--ttft-only`, disk queue 1, four alternating fresh-process loads (on / off / off / on): TTFT 8K 14.9 → 12.7 s first request and 13.2 → 11.6 s second (off → on, −15 % / −12 %), 32K 43.7-43.8 s in every load (tie); per load the prefill read 3.5-4.0 GB from the unit file instead of 9.6 GB (−60 %) and the decode residency restore took 2.5-2.9 s instead of 4.1-4.6 s
- **Implementation / evidence:** [GLM RTX guide](../src/cuda/models/glm/README.md), [cache hook](../src/cuda/models/glm/producer/expert_tier.hpp)

<a id="glm-rtx-disk-queue"></a>

### RTX file reads in flight

**Engine:** `glm-rtx`. **Control:** `--tier-disk-queue`. **Default:** regime auto.

Unit-file reads in flight in a three-tier open; `auto` picks 4 / 6 / 8 from the read locations, at most the staging buffers.

- **Preconditions:** Three-tier open that reads units from the unit file; each reader's bounce buffer is billed to pinned host memory.
- **Automatic selection:** Plan at queue 1 first. If `file_units * 100 >= total routed units * 70` (planner counters `disk` and `keys`), re-plan exactly as explicit `auto`, billing `auto_disk_queue_bound` readers; otherwise keep 1. Staging must be >= 2 and reader buffers must fit pinned host memory; otherwise fall back to 1. Explicit `auto` and numeric queues keep their meanings.
- **Fallback notice:** Readers that do not fit fall back to 1. Receipts report the resolved count and selection source with the queue-1 file share rounded to a whole percent. Landing blocks require explicit `auto` or a queue > 1; a charged plan that does not fit is refused.
- **Exactness evidence:** Same output bytes (tokens, logits, state) at any queue.
- **Off switch:** `--tier-disk-queue 1`
- **Measured gain:** Auto vs 1 at about 76 % file share (24 GiB VRAM + 32 GiB RAM) was never slower in the latest measured decode cell means: 1K cold / warm +42 / +35 %, 8K cold / warm +33 / +16 %. Earlier one-drive cells were +9..+42 % in seven of eight (remaining -3.4 % traced to drive read phases); two-drive stripes +26..+38 %. Single loads vary up to 2x, so the gain size is uncertain. At about 61 % (48 GiB + 32 GiB), one earlier night observed cold-1K decode -32 % against the queue-1 mean; warm 1K +3 %, cold 8K +7 %, warm 8K +1 %. A later set at the same budget reversed the cold-1K result: auto +8.4 % pooled, every auto arm faster. The 70 % cut remains a conservative empirical cutoff: 61 % stays at 1. Full card (about 1-4 % at tile 2048) tied in TTFT (8K +0.6..+2 %, 32K equal), so it stays at 1.
- **Implementation / evidence:** [GLM RTX guide](../src/cuda/models/glm/README.md)

<a id="glm-pf-seqpar"></a>

### Prefill sequence-parallel residual/mHC

**Engine:** `glm`. **Control:** `STRIX_GLM_PF_SEQPAR` (`auto`, `1`, `0`). **Default:** `auto`.

On an even prefill chunk of at least 2 rows, each rank runs the residual/mHC/norm work on half of the rows and the halves are joined by an overlapped all-gather. With pipeline depth 2 and a row count divisible by 4, each half is split into two tiles. Odd and single-row chunks use the legacy path.

- **Preconditions:** World 2 with a TP2 communicator, no external exchange, no KV sharding; even chunks of at least 2 rows.
- **Fallback notice:** `auto` declines with a reason on stderr and uses the legacy path; `1` on an ineligible run throws; ranks that resolve different policies throw.
- **Exactness evidence:** Not stated here; this entry does not claim bitwise equality with the legacy path.
- **Off switch:** `STRIX_GLM_PF_SEQPAR=0` (legacy path)
- **Measured gain:** Not stated here.
- **Implementation / evidence:** [GLM README](models/glm-5.3/README.md#glm-pair)

<a id="glm-pf-scratch-route"></a>

### Prefill scratch route and attention query window

**Engine:** `glm`. **Control:** `STRIX_GLM_PF_SCRATCH` (`auto`, `full`, `routed`), `STRIX_GLM_PF_ATTN_QWIN` (`auto` or 0..65536). **Default:** `auto` / `auto`.

The load admits the first prefill memory plan that fits, in this order: full scratch with full-chunk attention, routed scratch with full-chunk attention, routed scratch with a 2048-query attention window. KV sharding in AUTO is tried only after every replicated candidate fails. Startup prints the admitted plan on a `glm capacity:` line.

- **Preconditions:** GLM prefill load; explicit values select that plan directly.
- **Fallback notice:** The `glm capacity:` line reports the admitted scratch route and query window.
- **Exactness evidence:** Host admission-matrix tests; native byte, TTFT and capacity qualification is not stated here.
- **Off switch:** `STRIX_GLM_PF_SCRATCH=full` and `STRIX_GLM_PF_ATTN_QWIN=0` force full scratch and full-chunk attention.
- **Measured gain:** Not stated here.
- **Implementation / evidence:** [admission](../src/glm/prefill/glm_pf_load_admission.hpp), [GLM README](models/glm-5.3/README.md#glm-pair)

<a id="glm-pf-variants"></a>

### Prefill kernel variant selectors

**Engine:** `glm`. **Control:** `STRIX_GLM_PF_*` variant variables. **Default:** the newest variant of each.

| Variable suffix | Allowed values | Default |
|---|---|---|
| `HC` | 2, 1 | 2 |
| `MLA` | 2, 1 | 2 |
| `IDX` | 3, 2, 1 | 3 |
| `SELECT` | 2, 1 | 2 |
| `OBAR` | 10, 7, 6, 5, 4, 2 | 10 |
| `MLA_GEMM` | 3, 2, 1 | 3 |
| `SCORES` | 7, 6, 5, 4, 3, 2 | 7 |
| `KDA_SCAN` | 5, 3, 1 | 5 |
| `DENSE_ROWS` | 4, 3, 2, 1 | 4 |
| `DENSE_FORM` | 0, 1, 2, 3, 4, 5, 6, 7 (physical form of `DENSE_ROWS=4`; 0 = automatic per shape) | 0 |

- **Preconditions:** Any set value, empty included, must be in the allowed list.
- **Fallback notice:** None; an unknown or empty value throws `ENV='v' is not a known variant (allowed: ...; unset = D)`.
- **Exactness evidence:** See each variant's own entry.
- **Off switch:** Set the variable to an older allowed value.
- **Measured gain:** Not stated here.
- **Implementation / evidence:** [variants](../src/glm/prefill/glm_pf_variants.hpp)

<a id="glm-idx-wmma"></a>

### Indexer scores on WMMA: exact selection by default, FAST modes opt-in (glm-idx-wmma)

**Engine:** `glm`. **Control:** `STRIX_IDX_WMMA`. **Default:** ON (`exact`, same selected pools as the exact kernels); `=0` runs the exact v3 kernel alone; `=f16` / `=1` / `bf16` are opt-in FAST identities.

The prefill DSA indexer scores (per row: ReLU of the 32 head dots times the head weight, summed over heads, for every
pooled key) run on the shared indexer score core (`src/attn_core/index_score_wmma.hpp`, tile helpers in
`src/attn_core/wmma_types.hpp` / `wmma_frag.hpp`) instead of the exact v3 kernel: 128 query vectors per work-group
in registers, 128-key tiles in a swizzled LDS tile, 16x16x16 WMMA with FP32 accumulation, head-sum epilogue in
registers. Both operands (FP32 queries and pooled keys) are rounded to the operand type: `STRIX_IDX_WMMA=f16` (the
measured setting: faster and closer) or `=1` / `bf16`. The top-k selection kernels are unchanged.
`STRIX_IDX_WMMA_AUDIT=1` rescores every call with the exact kernel and prints the per-row top-512 recall
(diagnostic, synchronous, slow).

**Exact mode (default).** The scores come from the FP16 WMMA kernel; a second kernel (`idx_refine_rows_kernel`) then
brackets the cut-off of each row (the 512th largest key, three histogram passes), bounds the row's score error by
`delta = sum_h |w_h| * f16_dot_error(|q_h|, max_p |k_p|) / sqrt(128)` (operand rounding 2^-11 per operand plus an
accumulation allowance, `src/attn_core/index_score_band.hpp`) and recomputes every pool within `2 delta` of the
cut-off with the dot and head chains of the exact v3 kernel. By the band rule the unchanged selection and window-merge
kernels then return the pool lists of the exact path, ties included. With several pool windows the retained
candidates are rescored through their pool ids; when the pools are staged one window at a time, a row that still
has windows to come rescores everything at or above the cut-off band, so the keys it retains are exact values. A row
whose bound is not finite (operand outside the FP16 range, non-finite input) rescores all of its pools. The key
buffer holds WMMA values outside the band, so byte comparisons of that buffer need `STRIX_IDX_WMMA=0`.

- **Preconditions:** prefill indexer rows with more pools than the always-kept set (shorter rows keep the exact path); the `--tf` scoring path does not use it.
- **Automatic selection:** exact mode always, unless `STRIX_IDX_WMMA` is set. The FAST modes are opt-in.
- **Fallback notice:** exact mode: none (same identity, agreement value 0 like `STRIX_IDX_WMMA=0`). FAST modes: each rank prints `prefill identity glm-idx-wmma FAST (STRIX_IDX_WMMA=...)`; two ranks: the mode is part of the startup agreement (config bits 15-16); modes without the decode handshake refuse it. GLM takes 0, 1, bf16, f16 or exact; other values fail closed.
- **Exactness evidence:** FAST identity. Synthetic (strix-hip-idx-wmma-glm-tests): pool recall@512 f16 0.99988 / bf16 0.9991, score rel-L2 f16 1.9e-4 / bf16 1.5e-3. Pair 8K FAST prefill (PF_WMMA=1 config), f16: in-engine recall@512 0.99974 (min 0.9941), prefill-logits KL 0.00052, 64 same-context decode steps KL mean 0.0021 (max 0.036), top-1 100 %, greedy 64/64 ids identical; bf16: KL 0.0011, top-1 98.1 %, greedy diverges at step 51. FAST gate, `f16` against `STRIX_IDX_WMMA=0` inside the FAST prefill profile (four prompts of 8.2K to 9.3K tokens where the indexer acts, teacher-forced logits of the last 512 rows each, 2048 rows): pooled KL 0.0068 (per prompt 0.0186 / 0.0041 / 0.0008 / 0.0037), top-1 agreement 97.8 %, dNLL 0.0000; reference NLL 0.88 / 0.26 / 0.008 / 1.00 nats per token. It passes KL <= 0.02, top-1 >= 93 %, dNLL <= 0.01, but `f16` stays opt-in: against the exact default it is not measurably faster (8K last repetition 8.542 / 8.532 s against 8.529 to 8.563 s), and its composition with the FAST profile against the exact engine has no receipt of its own. **Exact mode:** exact identity. Kernel test: token lists equal to the v3 path entry for entry at six shapes (single window, several windows, windows staged one at a time; 300 to 2048 rows, up to 30720 positions). Pair prefill 8K, exact profile: logits, state and decoded tokens equal on both ranks against `STRIX_IDX_WMMA=0`, and the teacher-forced logits of the last 512 rows are byte-identical on both ranks. Pair FAST-profile prefill at 8K, 20K and 32K: logits and state hashes equal on both ranks. In-engine audit (8K, 22 calls, 67.5K rows): top-512 recall 1.00000 on every row; 11.0 % of the scores are rescored.
- **Off switch:** `STRIX_IDX_WMMA=0` (nothing from the core runs: the exact v3 kernel alone).
- **Measured gain:** Kernel (gfx1151): 4096 x 2048 rows exact v3 2.05 ms -> f16 1.14 ms (1.80x), bf16 1.51 ms; 28672 x 2048 13.9 -> 8.3 ms (1.67x). Pair 8K FAST, f16, fresh process per arm, 2 ABAB pairs: 11.32 -> 11.13 s (-0.19 s, -1.7 %). 32K: 2 pairs -5.24 / +0.80 s, not resolved (arm spread larger than the effect). **Exact mode:** kernel (gfx1151): 4096 x 2048 rows 2.02 -> 1.70 ms (1.19x), 28672 x 2048 rows 13.70 -> 9.87 ms (1.39x; windows staged one at a time 13.76 -> 10.10 ms, 1.36x). Pair FAST-profile prefill 8K, three prefills per process, last repetition: 8.568 / 8.567 / 8.555 s with `=0`, 8.529 / 8.530 / 8.563 / 8.544 s by default (-0.02 s, -0.25 %). 32K, fresh process per cell: 35.80 to 36.75 s with `=0` (4 cells), 35.41 to 36.76 s by default (3 cells): not resolved, the cell spread is larger than the effect (the indexer is about 1.3 s of the 32K prefill).
- **MiniMax:** the same core scores the MiniMax MSA prefill index; see [exact index selection through WMMA scores](#minimax-idx-wmma-exact) (default, exact) and its FAST modes.
- **Implementation / evidence:** [core](../src/attn_core/index_score_wmma.hpp), [mode](../src/attn_core/index_score_mode.hpp), [GLM policy](../src/glm/prefill/glm_prefill.hip), [startup agreement](../apps/glm_rank_startup.hpp), [test](../tests/hip_idx_wmma_tests.hip)

<a id="minimax-idx-wmma-exact"></a>

### Exact index selection through WMMA scores (minimax-idx-wmma-exact)

**Engine:** `minimax`. **Control:** `STRIX_IDX_WMMA`. **Default:** ON (`exact`); `STRIX_IDX_WMMA=0` runs the VALU index kernels.

The MSA prefill index picks, per row and index head, the 15 best 128-position blocks before the newest one. The
default path scores every block on the shared WMMA index core (`src/attn_core/index_score_wmma.hpp`) with the query
split into a BF16 value plus the BF16 rounding of its FP32 residual (two WMMA terms per dot, the BF16 keys are the
cache bits), which bounds the score error by `delta = 2^-13 * |q| * |k| * scale`. A second kernel then finds the
cut-off of each selection and rescores only the blocks within `2 delta` of it with the arithmetic of the VALU kernel
(same per-dot FMA order, same maximum). By the band rule in `src/attn_core/index_score_band.hpp` the unchanged
selection kernel then returns exactly the set of the VALU path, ties included. The score buffer itself holds WMMA
values outside the band, so byte comparisons of that buffer need `STRIX_IDX_WMMA=0`.

- **Preconditions:** prefill rows with more than 16 blocks (shorter rows select every block and skip the index).
- **Automatic selection:** always, unless `STRIX_IDX_WMMA` is set.
- **Fallback notice:** none (same identity). `STRIX_IDX_WMMA_AUDIT=1` rescores every call with the VALU kernel and prints the per-row selection recall (diagnostic, synchronous, slow).
- **Exactness evidence:** exact identity. Kernel test (strix-hip-idx-wmma-mm-tests): every (row, head) selection equals the VALU selection at 2K, 8K and 32K positions, score error at most 1.8e-5 against a bound of 2 delta. Pair prefill, in-engine audit over 2.2M (row, head, layer) selections on three 8K prompts: recall 1.00000, minimum 1.0000; state, final-row and result hashes equal to the `STRIX_IDX_WMMA=0` run on all three, and equal to the published 8K and 32K anchors in every timing cell.
- **Off switch:** `STRIX_IDX_WMMA=0`.
- **Measured gain:** index kernel (gfx1151, 4096 rows x 2 heads): at 8K positions 4.86 -> 1.66 ms (2.9x), at 32K positions 25.6 -> 5.45 ms (4.7x). Pair prefill TTFT 32K, fresh process per cell, 4 pairs in both orders: 57.66 -> 52.62 s (-5.04 s, -8.7 %; pairs -5.24 / -5.06 / -4.84 / -5.01). 8K: 6 pairs, median pair -0.07 s, not resolved (cell spread 12.8-15.9 s).
- **FAST modes (opt-in, not qualified):** `STRIX_IDX_WMMA=bf16x2` (split query without the rescoring) and `=1` / `bf16` (rounded query) change a few selections (flip rate below 5e-6 and 6e-4) and fail the FAST gate on chat-wrapped prose / code / data at 8K: pooled KL 0.47 / 0.69 (limit 0.02), top-1 agreement 87.6 % / 85.9 % (limit 93 %). They stay switches for measurements only.
- **Implementation / evidence:** [core](../src/attn_core/index_score_wmma.hpp), [band rule](../src/attn_core/index_score_band.hpp), [mode](../src/attn_core/index_score_mode.hpp), [MiniMax policy and rescoring kernel](../src/minimax/attn/msa_fused.hip), [test](../tests/hip_idx_wmma_tests.hip)

## Qwen RTX PRO standalone

<a id="qwen-rtx-ple-a8"></a>

### PLE projections on the shared dense A8 projection (FAST form `ple_a8`)

**Engine:** `qwen-rtx`. **Control:** `--ple-a8 on|off`, `STRIX_QRTX_PLE_A8` (lever row `ple_a8`, identity `qwen-cuda-ple-a8-v1`). **Default:** off (opt-in under `--profile fast`; not a FAST bundle member until its gate passes).

In a prefill block the PLE key projection (2560 -> 10240) and value projection (2560 -> 2560) read the same gathered rows.
Under `ple_a8` they are two segments of one shared dense A8 projection (one activation quantize, one int8 tensor-core
launch, the `dense-a8-v1` projection contract) instead of two FP32 lane-chain launches. Verify and decode windows keep the
exact projections.

- **Preconditions:** CUDA Qwen MoE prefill blocks under `--profile fast` with `--ple-a8 on` (the row is runnable under `fast` only).
- **Automatic selection:** none.
- **Exactness evidence:** FAST class (changes the PLE keys and values). FAST gate: not run yet. The arithmetic contract and the prefix identity name the form when it is on; off, the same launches run as before.
- **Off switch:** `--ple-a8 off`; `STRIX_QRTX_PLE_A8=0` (the default).
- **Measured gain:** Not yet measured.
- **Implementation / evidence:** [call site](../src/cuda/models/qwen/qwen_prefill_driver.cu), [lever row](../include/strix/profiles/qwen_cuda.hpp), [no-model bench](../tests/cuda/qwen_ple_a8_bench.cu)

<a id="qwen-rtx-prefix-cache"></a>

### Prompt prefix cache

**Engine:** `qwen-rtx`. **Control:** `--prefix-cache`, `STRIX_QRTX_PREFIX_CACHE`. **Default:** ON.

`strix-cuda-qwen-serve` keeps exact checkpoints of the prompt state in blocks of 256 tokens; a request restores
the longest cached prefix of its token ids and prefills only the rest.

- **Preconditions:** `strix-cuda-qwen-serve`; a request whose token ids share at least one 256-token block with an earlier prompt in the same process and the same compatibility key.
- **Automatic selection:** On for every request; checkpoints at the last block boundary before the final prompt token and every 16,384 tokens, in pinned host RAM (`--prefix-cache-host-mb`, default min(8192 MiB, 25 % of available RAM)), LRU-evicted. A capture that does not fit is skipped.
- **Fallback notice:** A miss, a key mismatch or a skipped capture runs the full prefill; a request never fails because of the cache.
- **Exactness evidence:** `qwen_prefix_cache_e2e` 16/16: state digests, 64 ids and logit hashes of a fresh prefill equal checkpoint-continue, restore into another session, changed suffix and changed boundary token, sync and overlapped prefill. HTTP on vs off, 48-50K-token agent turns: outputs identical 8/8.
- **Off switch:** `--prefix-cache off`; `STRIX_QRTX_PREFIX_CACHE=0`
- **Measured gain:** No throughput figure published yet. Follow-up agent turns report 48,128-49,664 restored tokens in `cached_tokens`.
- **Implementation / evidence:** [Qwen RTX serve guide](models/qwen3.8/rtx-serve.md#prompt-prefix-cache), [cache](../apps/cuda_qwen_prefix_cache.hpp)

<a id="qwen-rtx-expert-wide-tile"></a>

### Tensor-core expert wide tile form (128 rows)

**Engine:** `qwen-rtx`. **Control:** `--expert-wide-tile on|off|N`, `STRIX_QRTX_EXPERT_WIDE_TILE` (lever row `expert_wide_tile`). **Default:** off (opt-in until its timing receipt).

A prefill launch whose experts receive at least N rows each on average cuts 128-row CSR tiles and runs them in
512-thread blocks: each warp keeps one column block and one weight row per lane (32 accumulators per thread, as the
64-row tile form), so a 128-row run of an expert decodes its weight codes once instead of twice. MMA count, activation
bytes per row and warps per SM do not change. N is a planner parameter per device: the no-model tile bench prints it
(`TILEWIDE min_rows=N`); `on` uses the builtin value (128, provisional).

- **Preconditions:** CUDA Qwen MoE with `gsq_bf16_mma` experts (the FAST expert arithmetic) on prefill launches above 16 rows; decode steps keep the decode form.
- **Automatic selection:** none yet; when on, the launch picks the wide form from its average rows per expert.
- **Exactness evidence:** Exact schedule trait: a wide tile is exactly two consecutive 64-row tiles; every row keeps its m16 position and order and each output's MMA and scale-FMA sequence is unchanged, so outputs are bitwise the tile form (host test on edge counts and 200 random 512-expert routings; the bench compares both forms' device hashes). Contract and bundle id do not change.
- **Off switch:** `--expert-wide-tile off`; `STRIX_QRTX_EXPERT_WIDE_TILE=0` (the default).
- **Measured gain:** Not yet measured.
- **Implementation / evidence:** [kernels](../src/cuda/core/moe_a8_mma.cuh), [form contract and launch rule](../src/cuda/core/native_mma.hpp), [lever row](../include/strix/profiles/qwen_cuda.hpp), [bench](../tests/cuda/qwen_moe_tile_bench.cu)

<a id="qwen-rtx-expert-decode-tile"></a>

### Tensor-core expert decode tile form

**Engine:** `qwen-rtx`. **Control:** `--expert-decode-tile`, `STRIX_QRTX_EXPERT_DECODE_TILE` (lever row `expert_decode_tile`). **Default:** ON.

A row routes to an expert at most once, so a step of at most 16 rows gives every expert tile at most one m16 block.
Those launches of the tensor-core GSQ expert kernels bind one accumulator block instead of four. The freed registers
hold a three-group ring of weight fields in flight, where the tile form keeps a one-group lookahead.

- **Preconditions:** CUDA Qwen MoE with `gsq_bf16_mma` experts (the FAST expert arithmetic) or `gsq_i8_turbo` experts (the TURBO int8 arithmetic, same trait and ring; measured on the device without a model, see Measured gain; the nested TURBO profile runs FAST's experts in decode windows, so this form runs under `--profile turbo --expert-turbo-rows off` only); steps of at most 16 rows (decode, MTP verify windows, and a prefill block of at most 16 rows: a short prompt or a tail block). Prefill blocks of more than 16 rows keep the tile form; the exact profile runs no tensor-core experts.
- **Automatic selection:** On in every profile (an absent lever row = on); the launch picks the form from the step's row count. A wider tile under the decode form fails closed.
- **Exactness evidence:** Same MMAs and scale FMAs in the same order for every output (bitwise the tile form). The tile form compiles to the previous instructions for every type except the IQ2_S project kernel (schedule only, same floating-point opcode multiset). Greedy ids equal on prose, edit and json; teacher-forced FAST logits of the decode form identical to the tile form (`--expert-decode-tile off`) on 645 rows of five contents (prose, edit, json, code, an 8K prompt). Contract and bundle id unchanged; `qwen_cuda_profile_host_test` checks the switch, serve == CLI and the unchanged id.
- **Off switch:** `--expert-decode-tile off`; `STRIX_QRTX_EXPERT_DECODE_TILE=0`
- **Measured gain:** RTX PRO 6000 600 W, FAST served decode e2e: prose 127.22 -> 137.6 / 138.98, edit 342.37 -> 380.98 / 378.97, json 287.14 -> 316.32 / 317.26 tok/s (one run before, two runs after). int8 form (`gsq_i8_turbo`, no model: routed-expert calls per storage-type pair, weighted by the model's layer mix to a 48-layer step, same card): int8 decode form vs FAST BF16 decode form -0.05 / -0.32 / -1.26 ms per step at 1 / 4 / 16 rows, vs the int8 tile form -0.52 / -1.49 / -6.87 ms; every decode form bitwise its tile form on the device. Not yet measured: end-to-end decode with int8 windows.
- **Implementation / evidence:** [kernels](../src/cuda/core/moe_a8_mma.cuh), [form constants](../src/cuda/core/native_mma.hpp), [lever row](../include/strix/profiles/qwen_cuda.hpp)

<a id="qwen-rtx-turbo-experts"></a>

### TURBO: int8 tensor-core experts on large prefill blocks

**Engine:** `qwen-rtx`. **Control:** `--profile turbo`; regime `--expert-turbo-rows N`, `STRIX_QRTX_EXPERT_TURBO_ROWS` (lever rows `expert_turbo`, `expert_turbo_rows`). **Default:** off in the model preset pending bundle qualification.

`--profile turbo` runs every FAST lever and adds the int8 tensor-core experts (`gsq-iq-i8mma-turbo-cuda-v1`: A8 int8
activations x integer codes on int8 IMMA, one FP32 FMA per group) on prefill blocks of at least N rows (N = 512). Decode
and MTP verify windows and smaller blocks run the FAST BF16 experts, so TURBO decode is FAST decode.

- **Preconditions:** CUDA Qwen MoE (`strix-cuda-qwen-serve`, `qwen_tf_logits`) with GSQ expert packs admitted for both arithmetics; `--profile turbo` given explicitly. The bundle is not marked qualified (`qwen-cuda-turbo-bundle-v2`; it runs FAST's arithmetic in decode, whose decode-class gate is still open).
- **Automatic selection:** none; the rule is part of the arithmetic contract (`+experts[prefill_rows>=512:...]`), the identities and the bundle id; `--print-effective-config` prints `expert_regime`.
- **Exactness evidence:** TURBO class (bit-changing, lower precision than FAST). 32K logit gate against the exact reference, 4 prompts x 128 teacher-forced rows: KL 0.00906, top-1 0.9844, dNLL +0.00102 (bar KL <= 0.02, top-1 >= 0.93, dNLL <= 0.01); int8 in every MoE call: KL 0.00948, top-1 0.9785, dNLL +0.00543. Two loads wrote bitwise-identical TURBO logits.
- **Off switch:** omit `--profile turbo`; `--expert-turbo-rows off` = int8 in every MoE call (decode windows included).
- **Measured gain:** RTX PRO 6000 600 W, TURBO vs FAST, two runs each: 8,076-token TTFT -7.2 % cold / -6.7 % warm; 32,652-token prefill -6.4 % cold / -6.6 % warm; decode e2e equal within noise (same arithmetic in every window).
- **Implementation / evidence:** [int8 expert kernels](../src/cuda/core/moe_turbo_i8.cuh), [profile column](../include/strix/profiles/qwen_cuda.hpp), [regime rule](../include/strix/cuda/qwen_options.hpp), [gate](../scripts/bench/cuda/qwen_fast/gate.sh)

<a id="qwen-dense-cuda-profile"></a>

### Qwen dense 27B CUDA product profile

**Engine:** `qwen-rtx` (dense 27B). **Control:** `--profile exact|default|fast|quality` on `strix-cuda-qwen35-decode` and `strix-cuda-qwen35-spec`. **Default:** `exact` (no option changed).

One word selects every FAST lever qualified for the run's regime (weights source, route, prompt length), from the data table
`include/strix/profiles/qwen_dense_cuda.hpp`, through the shared resolver (`strix::profile::resolve`). Both CLIs resolve the same table.

- **Preconditions:** `fast` applies `--prefill-arith fast4` + `--prefill-gdn chunk16tc` on the decode CLI's large prefill with `--turbo-weights onfly|converted`, and `--prefill-attn8 on` from 8,192 prompt tokens. On the spec CLI's decode windows with `--turbo-weights onfly|converted` it applies `--split-k fast` ([split-K FAST](#qwen-dense-cuda-splitk-fast)). Every other regime (exact pack, native NVFP4; split-K on the decode CLI, where `fast` already applies FAST4 and that combination has no gate) keeps its levers pending and runs exact. `turbo` is refused.
- **Automatic selection:** none outside `--profile fast`; `quality` has no rows here and equals `default`.
- **Fallback notice:** the `profile:` block of the effective config lists each lever as `profile` (with the identity it turns on), `explicit-cli`, `off` or `pending` with the regime it needs.
- **Exactness evidence:** `exact` leaves every option and the effective config unchanged (host test `strix-qwen35-dense-profile-host-tests`). FAST levers carry their own identities (`-pf-fast4`, `-gdnc16`, `-a8`, `-skf1`) and their gates: FAST4 + chunk16 8K / 32K passed; attn8 32K passed; split-K FAST passed.
- **Off switch:** `--profile exact` (or no word), or the lever's own option (`--prefill-arith exact`, `--prefill-gdn serial`, `--prefill-attn8 off`, `--split-k exact`).
- **Measured gain:** none of its own (selection only): the levers' figures apply, e.g. FAST4 + chunk16 at 8K 13,437-13,714 tok/s; split-K FAST on the spec CLI below.
- **Implementation / evidence:** [profile table](../include/strix/profiles/qwen_dense_cuda.hpp), [toggles](toggles.md#profiles-exact-vs-fast)

<a id="qwen-dense-cuda-decode-attn8"></a>

### Qwen dense 27B CUDA decode attention on an e4m3 K/V shadow (FAST `decode_attn8`, opt-in)

**Engine:** `qwen-rtx` (dense 27B). **Control:** `--decode-attn8 on|off` on `strix-cuda-qwen35-decode` and `strix-cuda-qwen35-spec`. **Default:** off; `--profile fast` does not turn it on until its quality gate passes. **Class:** FAST (bit-changing, quality-gated).

Decode and verify attention read an e4m3 shadow of the K/V cache instead of the BF16 rows: persistent CTAs over (2,048-key
chunk, kv head, block of 128 (row, q-head) pairs), each K/V tile read once per kv head per step, S and P*V on e4m3 tensor
cores (`mma m16n8k32`) with FP32 accumulation and FP32 online softmax, then a per-row combine over the chunks. The shadow
rows of a step are written from device positions (graph-safe); the BF16 cache stays the source of truth. A trait of the
shared per-layer entry `attention_decode_kv` (null shadow = the exact BF16 row-shared walk) in the CUDA e4m3 attention family
(`src/cuda/core/attn_flash8.cu`), no separate family. Slot batches and the MTP block keep the BF16 form.

- **Preconditions:** CUDA Qwen dense 27B, main session; on the spec CLI it also covers the prefill windows.
- **Automatic selection:** none (no `qualified` regime in `include/strix/profiles/qwen_dense_cuda.hpp`).
- **Exactness evidence:** identity suffix `-d8`. Inside the FAST class a verify of R rows gives the same bits as R one-row
  decode steps (absolute chunks, per-row skip / scale / combine; device test). Without the lever the engine calls the exact
  `attention_decode` as before: the exact attention kernels and the e4m3 prefill kernels are machine-code identical to the
  code without this trait. Quality gate (8K / 28K / 64K): not run yet.
- **Off switch:** `--decode-attn8 off` (the default), or `--profile exact`.
- **Measured gain:** not yet measured.
- **Implementation / evidence:** [e4m3 attention family](../src/cuda/core/attn_flash8.cu), [entry](../include/strix/cuda_core/attention.hpp), [device test](../tests/cuda_core/cuda_core_test.cu), [profile test](../tests/qwen35_dense_profile_host_tests.cpp)

<a id="qwen-rtx-commit-async"></a>

### Asynchronous decode commit tail

**Engine:** `qwen-rtx`. **Control:** `STRIX_QRTX_COMMIT_ASYNC`. **Default:** off (`0`) until its timing receipt.

After a verify window the decode commit (recurrent-state replay of the accepted rows, conv rollback, MTP cache rows)
used to end with a stream synchronisation. With the switch on the commit returns once its work is queued; the draft
queues behind it, the next verify window synchronises first, and the host does its between-step work meanwhile.

- **Preconditions:** CUDA Qwen MoE decode (`strix-cuda-qwen-serve`).
- **Automatic selection:** none.
- **Exactness evidence:** Scheduling only: the same launches in the same order on one stream, host synchronisations removed; the commit tail reads no pinned host input, and every reader that rewrites pinned inputs synchronises first (host test of the shared protocol). Emitted ids, logits and state bits unchanged by construction. A device fault in the tail surfaces at the next synchronisation and fails that step.
- **Off switch:** `STRIX_QRTX_COMMIT_ASYNC=0` (the default).
- **Measured gain:** Not yet measured.
- **Implementation / evidence:** [shared protocol](../include/strix/spec/verify/commit_tail.hpp), [CUDA binding](../src/cuda/models/qwen/qwen_prefill_driver.cu), [backend notes](engine/cuda-backend.md)

<a id="qwen-dense-cuda-splitk-fast"></a>

### Qwen dense 27B CUDA NVFP4 GEMV split-K FAST (`nvfp4-splitk-fast-v1`)

**Engine:** `qwen-rtx` (dense 27B). **Control:** `--split-k exact|fast` on `strix-cuda-qwen35-decode` and `strix-cuda-qwen35-spec`; `--profile fast` sets `fast` on the spec CLI. **Default:** `exact`. **Class:** FAST (bit-changing, quality-gated).

The NVFP4 GEMV splits K so that a call aims at 1,000 blocks (EXACT `nvfp4-splitk-exact-v1`). FAST keeps the same partial products
and uses fewer, longer K ranges per block on the shapes where a split-target sweep measured a gain (`include/strix/split_k_policy.hpp`,
rows for 188 SMs / cc 12.0: four projections at target 250, the fused gate+up pair at 500; the down projection keeps 1,000).
A device without a row runs the EXACT targets.

- **Preconditions:** NVFP4 weights (`--turbo-weights onfly|converted`); the table rows match the device (RTX PRO 6000 Blackwell). Both CLIs print the policy the device really runs (`split-k:` line: identity, SM count, compute capability); on a device without rows it reads `FAST requested, bits EXACT`, and the `-skf1` identity then names the request only, so ids and caches keyed by it must not cross devices. The policy is process-wide: every engine of a process shares it and the last initialised engine sets it.
- **Automatic selection:** `--profile fast` on the spec CLI (decode windows). On the decode CLI it stays pending: there `fast` already applies FAST4 + chunk16, and that combination has no gate yet.
- **Exactness evidence:** FAST identity `-skf1`. Gate EXACT -> FAST, 4 windows x 512 rows (converted pack): pooled KL 0.00000 (q99 9.5e-06), top-1 0.9990, dNLL -0.00000 (bar KL <= 0.02, top-1 >= 0.93, dNLL <= 0.01). Spec ids == FAST serial x1200 on code, think, English and Japanese prose; `--split-k exact` ids == the EXACT serial x1200.
- **Off switch:** `--split-k exact` (also under `--profile fast`), or `--profile exact`.
- **Measured gain:** RTX PRO 6000 at 600 W, converted NVFP4 pack, greedy spec decode (sub15d), 1,200 tokens, two strict A/B pairs of 3 runs each: think 262.02 / 261.66 -> 263.83 / 263.90 tok/s (+0.7 / +0.9 %), verify 14.07 / 14.08 -> 13.99 / 13.98 ms per step (-0.5 / -0.7 %); FAST also changes the accepted drafts on think (263 -> 262 steps, E 4.56 -> 4.58), so its tok/s is not a pure per-step figure: per step 17.399 -> 17.346 ms (-0.3 %); code 334.32 / 333.94 -> 335.53 / 336.18 tok/s (+0.4 / +0.7 %, within 3x the run spread), verify 14.94 / 14.94 -> 14.85 / 14.81 ms per step. GPU clocks 2,550-2,750 MHz across the four runs.
- **Implementation / evidence:** [policy](../include/strix/split_k_policy.hpp), [GEMV](../src/cuda/core/dense/nvfp4.cu), [policy test](../tests/split_k_policy_host_tests.cpp), [profile test](../tests/qwen35_dense_profile_host_tests.cpp)

<a id="qwen-dense-cuda-verify-prelaunch"></a>

### Qwen dense 27B CUDA spec: verify pre-launch behind the device-fed MTP draft

**Engine:** `qwen-rtx` (dense 27B). **Control:** `--prelaunch 0|1` on `strix-cuda-qwen35-spec`. **Default:** off (`0`) until its timing receipt.

The verify of a speculative block reads the drafted ids from the device feed slots instead of from the host: the MTP
chain queues the copy of its ids to the host, the verify graph is launched behind the draft on the same stream (a
32-thread gather kernel writes the ids into the verify inputs, then the same trunk graph runs), and only then does the
host wait for the ids. The host no longer stands between the last draft kernel and the first verify kernel.

- **Preconditions:** CUDA Qwen dense spec CLI with the MTP chain drafter (chain-only and hybrid blocks); other drafters and engines decline the pre-launch and run the serial form.
- **Automatic selection:** none yet; the CLI prints `prelaunch[TAG]: on|off, pre-launched steps N of M`.
- **Exactness evidence:** Scheduling only: the verify runs the same graph on the same position and id contents in the same stream order; emitted ids equal the serial greedy ids in every block (host tests: same MTP calls and proposals, feed slots resolve to the drafted ids, identical emitted ids and block traces with the controller on and off).
- **Off switch:** `--prelaunch 0` (the default).
- **Measured gain:** Not yet measured.
- **Implementation / evidence:** [contract](../include/strix/spec/block/block_drafter.hpp), [MTP chain](../include/strix/spec/mtp/mtp_chain.hpp), [CUDA binding](../src/qwen35/cuda/engine.cu)

<a id="qwen-dense-cuda-fast4-tile-bulk-feed"></a>
### Qwen dense 27B CUDA FAST4 tile GEMM: bulk stage feed

**Engine:** `qwen-rtx` (dense 27B, FAST4 prefill). **Control:** `--prefill-tile-feed bulk|lsu` on `strix-cuda-qwen35-decode`. **Default:** `lsu` (unchanged).

The FAST4 tile GEMM (W4A4, `nvfp4-tile-mma-f32-v1`) was bound by its stage feed, not by the tensor pipe: every one of the
eight MMA warps issued its share of the 1,728 16-byte copies of a 27,648-byte stage and the whole CTA met at a barrier once
per stage. The `bulk` feed of the shared tile family gives the copies to a producer warpgroup (one 1-D bulk copy per
contiguous record, 40 per stage, into a full / empty mbarrier ring); the MMA warps issue no copy instruction and wait per
warp for their stage. The stage holds the same bytes at the same offsets and every accumulator sees the same MMA order.

- **Preconditions:** `--prefill-arith fast4` (sm_120, NVFP4 weights): every FAST4 tile GEMM of the large prefill (gate/up GLU, down, q/k/v, o, the residual forms). Other prefill classes do not use the tile family; the effective config prints `prefill-tile-feed: n/a (FAST4 only)`.
- **Selection:** opt-in with `--prefill-tile-feed bulk` for FAST4 GEMMs. Set `STRIX_CUDA_FAST4_BULK_SHAPE=IN:OUT:EPILOGUE` with that option to compare one shape against the LSU feed. `EPILOGUE` is `store`, `residual`, `silu_mul` or `glu`. For GLU, `OUT` is the output width after SwiGLU. With a shape filter, other GEMMs use LSU. Without the bulk option the effective config prints `prefill-tile-feed: lsu`.
- **Exactness evidence:** Scheduling only, no identity suffix: device fixture `nvfp4_tile_device` bulk output equal to lsu bit for bit in 9 checks (store, residual, silu_mul and GLU forms, partial weight and activation tiles); host oracle `nvfp4_tile_host` checks that the bulk records write exactly the bytes of the lsu chunks; host tests pin the default and that the option never changes the engine identity.
- **Off switch:** `--prefill-tile-feed lsu` (also the default; preserves the incumbent launch path).
- **Measured gain:** Operator bench reported for RTX PRO 6000, 4,096 rows, no model, strict ABAB in one process: bulk / lsu = 0.934 gate/up GLU, 0.921 down, 0.929 down (residual), 0.850 o, 0.858 o (residual), 0.846 k/v, 0.977 q/k/v. The lsu form is reported as neutral versus main within noise on 7 shapes. These are operator-level results, not an end-to-end prefill qualification; retain lsu by default until that is measured.
- **Implementation / evidence:** [tile contract](../include/strix/cuda/core/nvfp4_tile.hpp), [sm_120 kernel](../src/cuda/core/arch/sm120/nvfp4_tile.cuh), [dense_big binding](../src/cuda/core/dense/dense_big.cu), [fixture](../tests/nvfp4_tile/tile_device.cu)

<a id="qwen-dense-cuda-pf-tf32-h16"></a>

### Qwen dense 27B CUDA prefill: TF32 GDN chunk scan and BF16 FFN hidden rows (FAST)

**Engine:** `qwen-rtx` (dense 27B). **Control:** `--prefill-gdn chunk16tc` and `--prefill-hid bf16` on `strix-cuda-qwen35-decode` (large prefill route). **Default:** `chunk16tc` under `--profile fast` (decode CLI large prefill, NVFP4 onfly/converted; 8K and 32K gates passed), otherwise off (`chunk16`); `bf16` stays off, `--profile fast` does not turn it on until its quality gate passes. **Class:** FAST (bit-changing, quality-gated).

Two traits of shared kernel families, no new family:

- `chunk16tc` (`gdn-chunk16-tf32-v2`, identity `-gdnc16t2`): the K2 scan of the chunked GDN prefill
  (`src/cuda/core/recur_chunk.cu`) runs its products on `mma.m16n8k8.tf32` with FP32 accumulation; the FP32 state stays in
  accumulator fragments for the whole launch (a key permutation inside each 8-key block makes the C fragment of one product
  the A fragment of the next). Every product runs in split TF32 (each operand = TF32 hi + TF32 lo, three mma per product,
  lo * lo dropped); sums, decays and the state stay FP32, so the error is FP32-class (the host emulation of the kernel loop
  holds the f32 trait's 2e-5 bound). The chunks and the K1 workspace are those of `chunk16`. The single-TF32 `-v1` lost
  bits where the recurrence carries or cancels them: the state write `S += U'^T K` put a 2^-11 error into every carried
  increment, the delta read `W S0` feeds the small residual `U = U~ - W S0`, and the output reads rounded `P U` and `Q S0`;
  its 8K gate failed one window on dNLL. Cost: 300 instead of 100 mma per chunk and warp.
- `bf16` hidden rows (`nvfp4-tile-h16-v1`, identity `-h16`): the fused gate/up epilogue of the FAST4 tile GEMM stores
  H = silu(gate) * up as BF16 (round to nearest even) and the down operand is quantised from those rows by the same
  quantiser core (exact widening). A compile-time trait of the tile kernels: the FP32 instantiations carry no H16 code.

- **Preconditions:** decode CLI large prefill; `bf16` hidden rows need `--prefill-arith fast4` and NVFP4 FFN weights.
- **Automatic selection:** `chunk16tc` through the `prefill_gdn` row of `qualified` in `include/strix/profiles/qwen_dense_cuda.hpp`; `bf16` none.
- **Exactness evidence:** `--profile exact` cannot reach either trait (host test `strix-qwen35-dense-profile-host-tests`);
  the FP32 scan kernels and the FP32 tile instantiations are machine-code identical to the code without the traits.
  `chunk16tc`: the device fixture puts the split-TF32 scan at FP32 class against the serial kernel (4,096 rows: output
  2.97e-7, state 2.55e-7; the single-TF32 `-v1` measured 2.44e-4 / 2.97e-4); quality gate PASS with `fast4` at 8K (2/2
  windows, pooled KL 0.01243, top-1 0.9727, dNLL -0.0108) and with `fast4` + `attn8` at 32K (2/2 windows, pooled KL
  0.00761, top-1 0.9727, dNLL -0.0047). `bf16`: quality gate not passed yet.
- **Off switch:** `--prefill-gdn chunk16` (or `serial`), `--prefill-hid f32`.
- **Measured gain:** RTX PRO 6000 at 600 W, 8K, one smoke run (not an ABAB series): `fast4` + `chunk16tc` 14,382 tok/s
  warm, against 13,437-13,714 for `fast4` + `chunk16` in earlier receipts; no-model GDN K1+K2 per 4,096-row launch f32
  1.399 ms -> split TF32 1.171 ms. `bf16`: not yet measured end to end.
- **Implementation / evidence:** [GDN chunk family](../src/cuda/core/recur_chunk.cu), [tile family](../src/cuda/core/arch/sm120/nvfp4_tile.cuh), [GDN host test](../tests/gdn_chunk/gdn_chunk_host.cpp), [tile host test](../tests/nvfp4_tile/tile_host.cpp), [profile test](../tests/qwen35_dense_profile_host_tests.cpp)

## Platform (kernel)

<a id="platform-perfopt"></a>

### GPU IOMMU PerfOpt

**Engine:** platform. **Control:** `amdgpu.iommu_perfopt` (kernel module parameter). **Default:** on: the lab nodes boot the PerfOpt kernel by default (permanent GRUB default on both nodes; `iommu_perfopt=-1`, the kernel logs "PerfOpt armed").

The integrated GPU reaches system memory without IOMMU translation; the IOMMU stays on and every other device,
including the USB4 controllers, keeps its translated domain. Trade-off: the GPU's own DMA is no longer contained
by the IOMMU.

- **Preconditions:** Kernel with AMD's PerfOpt patches (Linux 7.4 or the IOMMU tree) and the GPU in an identity domain; dedicated inference host without GPU unbind, VFIO, kexec/kdump or suspend.
- **Automatic selection:** On by default in a kernel that carries the patches; nothing in the engine selects it.
- **Fallback notice:** None at engine level; the kernel logs "PerfOpt armed" when active.
- **Exactness evidence:** Same kernel build, PerfOpt on vs amdgpu.iommu_perfopt=0, interleaved boots: tokens identical in every arm; GPU identity domain, USB4 NHIs still DMA-FQ, iommu_dma_protection=1, no AMD-Vi fault lines after two-node traffic.
- **Off switch:** `options amdgpu iommu_perfopt=0`, or boot the previous kernel
- **Measured gain:** Qwen 32K prefill +2.9 % / +3.1 % (two repeats, one node, same power, equal or lower GPU clock); DeepSeek two-node decode within +/-1 % with one node on PerfOpt, both-node run pending
- **Implementation / evidence:** [driver repo: PerfOpt](https://github.com/hyukudan/strix-halo-usb4-driver/blob/main/docs/PERFOPT.md)

<a id="platform-power-receipt"></a>

### Shared power and energy receipt

**Engine:** platform. **Control:** `STRIX_POWER_SAMPLER`. **Default:** ON when a power source is readable.

One host sampler thread reads what the machine exposes without elevated rights (amdgpu hwmon power, clock and
temperature; the powercap package energy counter when readable; cpufreq) and every engine reports the same block,
`strix-power-receipt-v1`: `energy_j`, `avg_w`, `peak_w` and `tok_per_j` for prefill and decode, the median GPU
clock, the maximum temperature, the sample count and the sources used. The energy is computed per domain
(package, accelerator, system) and the receipt names what it covers (`coverage`) and whether the window is fully
measured (`complete`, `covered_ms`); nothing is extended over a failed read or past the ring. See
[engine/power-receipt.md](engine/power-receipt.md).

- **Preconditions:** A readable source. A missing or unreadable source is reported as unavailable with the reason; the run continues.
- **Automatic selection:** Started by the device gate and by the HTTP server; an engine adds nothing.
- **Fallback notice:** `"available":false` with the reason per source in the receipt block; `"complete":false` with `covered_ms` when only part of the window was measured.
- **Exactness evidence:** Host-only measurement: no device call, no arithmetic. Qwen 8K prefill, sampler on vs off: logits file and generated tokens byte-identical.
- **Measured:** Measurement, not a speed lever. Qwen 8K real-text prefill, one node, default exact route, sampler on/off interleaved (ABAB): 1,755.9 / 1,744.5 tok/s on vs 1,752.9 / 1,733.5 off (no slowdown), logits and tokens identical. First receipts: prefill 577-588 J, 123.5-125.4 W mean, 150-152 W peak, 13.9-14.2 tok/J, median GPU clock 2,512-2,524 MHz, 84-92 C; serial greedy decode 128 tokens: 544 J, 95.7 W mean, 0.235 tok/J, 2,873 MHz.
- **Off switch:** `STRIX_POWER_SAMPLER=0`.

<a id="multi-device-gain-bar"></a>
### Multi-device gain comparison

- **Shared home:** `include/strix/pair/device_gain.hpp`
- **Preconditions:** Comparable single-device and multi-device costs per phase, under the same numerical class and workload. Prefill includes any handoff.
- **Admission:** The explicit `RouteRequest::multi_device_gain` requires both phases to clear their comparison. A missing or ambiguous comparison refuses the multi-device option, including pinned routes. Positive infinity for the single-device cost denotes a model that cannot fit on one device.
- **Evidence:** Fake-device planner and deployment fixtures. Device timings are pending.

<a id="platform-route-receipt"></a>

### Shared route receipt

**Engine:** platform. **Control:** `STRIX_ROUTE_RECEIPT`. **Default:** ON.

One shared block, `strix-route-receipt-v1`, says which kernel family actually ran each product (launches and rows),
which levers were requested and which took effect, and the reason code of every decline or bypass. The two ranks of
a pair compare a fingerprint of the numerical levers at start-up and refuse to run on different routes. See
[engine/route-receipt.md](engine/route-receipt.md).

- **Preconditions:** None. Family lines exist where an engine has launch-site hooks (MiniMax MoE prefill per layer, GLM dense prefill); every engine reports its levers and the explicitly set switches.
- **Automatic selection:** Armed by the device gate; the server adds the request window and the status view.
- **Fallback notice:** A bypass line (product, wanted family, reason, calls, rows) in the block; a fingerprint that differs between the ranks is a start-up error.
- **Exactness evidence:** Host-only counters: no device call, no arithmetic. Qwen 8K prefill, receipt on vs off: logits file and generated tokens byte-identical in all four runs.
- **Measured:** Observability, not a speed lever. Qwen 8K real-text prefill, one node, default exact route, receipt on/off interleaved (ABAB): 1,768.7 / 1,772.0 tok/s on vs 1,771.1 / 1,769.2 off. Qwen has no launch-site hooks, so this workload does not qualify counter overhead on instrumented MiniMax or GLM paths; that native measurement remains open.
- **Off switch:** `STRIX_ROUTE_RECEIPT=0` (counters and printed block; the rank comparison stays).

<a id="qwen-moe-route-bf16"></a>

### MoE route output BF16 storage candidate

**Engine:** `qwen`. **Control:** `STRIX_QPF2K_MOE_ROUTE_BF16=1` or
`--prefill-moe-route-bf16 on`. **Config key:** `prefill_moe_route_bf16`.
**Default:** OFF. **Status:** candidate; bit-changing; outside READY; needs qualification.

Rounds each DA16 FP32 route dot to BF16 with round-to-nearest-even, preserving NaNs
and infinities. The ordered merge widens each dot exactly to FP32 and retains the
existing slot-order FMA chain, nonfinite status checks, commit and output format.
Weights, activations and route weights retain their existing arithmetic.

- **Covered route:** full-row known-prefix fast FP16 MoE prefill, Q4_K/Q5_K gate/up,
  Q5_1/Q8_0 DA16 certificate down, effective tunes 80/82/88 (including XOR rows), ROUTE=14 and MC=1.
  The default vector merge/commit and scalar route (`STRIX_PREFILL_MOE_MERGE_VEC=0`)
  both widen BF16 in the admitted and device-side merge-zero/finish fallback branches.
  Native and YaRN long-context plain CLI routes are covered; this
  storage control adds no rotary site and leaves the YaRN rotary identity unchanged.
- **Declines:** other tunes, core/G3/P1, SMALL, non-DA16 F16X, GSQ, plain/decode and
  known-rows organizations, MTP, nested/serving, cache/session routes and CUDA.
  Unsupported geometry or weight formats are refused before execution. The ordinary
  serial suffix and subsequent decode retain their decode profile and FP32 route scratch.
- **Identity and inspection:** adds component bit 64 outside the default component set;
  the profile-pair hash changes. The storage descriptor is `fp16-v1+moeroute16`;
  OFF retains `fp16-v1` (`a0094634843e16ee`). `--print-effective-config` reports the
  requested environment, effective boolean, storage descriptor/hash and decline or
  suppression reason. HTTP capabilities explicitly report this candidate unsupported.
- **Memory:** logical route-dot row size and slot pitch halve. The arena allocation
  remains FP32-sized with its original per-row arena pitch; admission is unchanged.
- **Off switch:** `STRIX_QPF2K_MOE_ROUTE_BF16=0` (any value beginning with `0`),
  `--prefill-moe-route-bf16 off`, `--baseline`, `STRIX_BASELINE=1`, or
  `STRIX_QPF2K_DEFAULTS=0`. CLI selection overrides the candidate environment value;
  baseline and the master off switch suppress both.
- **Measured gain:** same build, plain CLI on one node, OFF vs ON in three alternating pairs:
  32K TTFT median **21.83 → 21.15 s** (per pair −0.78 / −0.68 / −0.66 s, mean **−3.2 %**),
  16K **10.38 → 10.11 s** (−0.19 / −0.27 / −0.27 s, mean **−2.3 %**); every pair faster,
  first generated token equal. The receipt reports the candidate active on the default route.
  262K YaRN (factor 2, serial route, 262,144-token prompt, `--profile default` vs `--profile fast`,
  two interleaved pairs, one run per arm): prefill **191.55 / 190.89 → 186.78 / 184.58 s**, mean
  **191.2 → 185.7 s (−2.9 %)**; decode 20.55-20.60 tok/s in both.
- **Qualification:** CPU option/identity/suppression tests and the native HIP fixture
  (scalar and vector merge, tunes 80/82/88, nonfinite status) pass. Model-fidelity
  qualification against its own references is pending; until it passes the candidate stays
  opt-in outside the `default` and `quality` profiles, and `--profile fast` applies it as a
  provisional row. YaRN model-fidelity and complete-workload qualification remain pending;
  host admission does not establish them.
- **Native fixture:** `ctest -R strix-hip-moe-route-bf16-tests --output-on-failure`
  covers both down formats, all three tunes, scalar/vector tails, top-k ten, padded tails, RNE ties, subnormals,
  infinities, NaNs, OFF byte equality and both merge/commit branches.

## HC normalized recompute

**FlashNext defaults ON with the WMMA HC output (OUT16).** At eligible qpf2k HC sites the folded inject + norm stores only the
four stream inverses of each row. The projection and the output rebuild every normalized value with the same two
pinned multiplies, so the FP32 normalized image (40 KB per row) is neither written nor read. Numerical identity is
unchanged: every written byte is equal, and the logits are identical at 8K and 32K.

Three parts make the route faster than the image:

- **Full-width projection** (`STRIX_QPF2K_HC_PROJ_TILE`, default 128 rows per block on rank 256 (Qwen4; EXACT,
  32K -17 ms 1x / -65 ms 2x, same logits and state hash) and 64 on rank 320, under the baseline,
  `STRIX_QPF2K_DEFAULTS=0` and GSQ; `=64` is the rollback; 32 and 16 selectable, 0 selects the five-column-block form). One block owns 64 rows and all 320 low outputs, so each normalized value is formed
  once instead of once per column block.
- **No unread FP32 low tail** (`STRIX_QPF2K_HC_LOW32`, default 0). The out16 output reads the FP16 low image only, so
  the projection no longer writes the 1,280-byte FP32 low values of each row (1.02 GB per 8192-row block over 97 HC
  sites). The check mode and every FP32 output still write them. `STRIX_QPF2K_HC_LOW32=1` restores the store.
- **Output epilogue.** The stream loads of a block are issued before the first pinned multiply. Interleaved with
  the pinned multiplies, each load was waited for alone.
- **Stream mirror.** Stream rows whose pitch is a multiple of 4096 bytes alias when a block reads many rows at the
  same column, which is what both consumers do. For such rows the folded inject + norm also stores the stream row
  into the unused first half of the row in the normalized workspace (pitch 42240 bytes), and the consumers read
  that copy. Sites without the fold keep the image.

Measured on one node, HC step of 8,192 rows (inject + norm, projection, output):

| stream row pitch | image | recompute | change |
|---|---|---|---|
| 20480 bytes (the engine's rows, mirrored) | 8.29 ms | 7.19 ms | -13 % |
| 20608 bytes (non-aliasing, no mirror) | 8.33 ms | 6.12 ms | -27 % |
| 20480 bytes without the mirror | 8.28 ms | 10.49 ms | +27 % |

End to end, same binary with the route off and on: 8K prefill -2.3 %, 32K prefill -2.1 %.

OFF: `STRIX_QPF2K_HC_RECOMPUTE_NORM=0`; restart. `=1` also admits the route with the lane-chain output forms, which
were not measured and therefore keep the image by default. Unsupported sites retain the image.
Qwen4 defaults to recompute in HIP FAST and TURBO with inject+norm, FP16 WMMA operands, OUT16 and qpf2k projection bit 3.
Use `STRIX_QPF2K_HC_RECOMPUTE_NORM=0` to restore the normalized image or `=1` to request recompute explicitly on an
eligible OUT16 route. The projection preserves the ascending WMMA K16 order and the
epilogue rebuilds the two pinned multiplies from the BF16 stream and its RMS inverse. Page-aligned input pitches
use a non-aliasing BF16 mirror in the normalized workspace. Both the CLI and the server use the known-prompt
launcher. The BF16 code and INT8 HC down variants retain their existing paths. On gfx1151 with the same TURBO HC
route, recompute reduced 8K prefill from 2548 to 2355 ms and 32K from 10819 to 9950 ms, with identical logits.

For the combine + inject + recompute fold, bit 8 of `STRIX_QPF2K_HC_MASK` selects an explicit LDS form. Wave 0
adds and rounds the combined BF16 row and shares its packets with the other three waves. For the mask `14`,
use `270` to test this form and `14` to restore the incumbent. Device identity and timing are pending.

See [admission, lifetime, resources and the native ticket](engine/prefill/hc-normalized-recompute.md).

## Measured profile receipts

Set `STRIX_PROFILE_STRICT_RECEIPTS=1` to require a winning recorded timing in the requested regime and an admitted
column for automatic FAST/TURBO promotion. A band reference must match the complete execution, including pack and
route settings outside the lever table, every effective lever identity, and the candidate identity. Historical grants
alone and provisional columns without explicit benchmark permission fall back to the lower tier. With the setting
unset, historical grants and band rows without a recorded reference retain compatibility admission. Explicit lever
settings keep their precedence. The control changes automatic FAST/TURBO admission.

## HC low-band layout

**Default ON (mode 3)** through decoder qpf2k defaults.
OFF: `STRIX_QPF2K_HC_LOWBAND=0`; restart. Baseline/defaults-off and injected
GSQ suppression follow the defaults table. Banded transposed low_t changes only
addresses; projection stage/WMMA/injection order and the shared output rank chains
are unchanged. Mode 3 also omits low16 stores only when no consumer reads them.
The route guard admits projection form 4 and FP32 output v3 band 16; output WMMA,
check mode, normalized16, inverse and other output/projection routes retain mode 0.
At at most 512 padded rows only the unused-store omission applies. Numerical,
kernel-plan and cache identities are unchanged. Native local CI passed 132/132
cases with no stray stores, including eight T8224 cases with 512-row pool rounding.
At 32K, last-row logits match mode 0 bitwise with `hc_output_wmma` OFF. Exact,
bitwise-checked; no timing claim. Low-band is inactive on the default route.

## PLE staged-gather acceptance fix

Unconditional correctness fix; no OFF switch. Successful independent row-0
consumption permits acceptance of the complete ordered deferred tail. Every row
and head ID still matches, including row 0. Failed staging and invalid IDs retain
the inline copy work list. Receipt staged_rows counts the full accepted block.
Copy semantics, numerical identities, worker-error fallback and slot events are
unchanged. CPU acceptance/fallback regression coverage is provided by
`strix-ple-staged-gather-tests`; native local CI passed the PLE launcher and staged-gather
fixtures. The staged versus `STRIX_PLE_PREPARED_ROWS_PREFETCH=0` gathered-byte comparison
remains open and nonblocking; the fixtures do not establish that comparison.

## Exact bundle control and reservation contract

Baseline (`--baseline` or `STRIX_BASELINE=1`) and `STRIX_QPF2K_DEFAULTS=0`
suppress early setup, eager loading, automatic T16384, compact images and
index batching. Baseline also suppresses low-band layout. An existing
`HIP_ENABLE_DEFERRED_LOADING` value remains under user control. The exact-FP16
master controls arithmetic options; it does not disable exact organization items.
Low-band mode 3 is live only on the exact-FP16 output route with
`hc_output_wmma` OFF, not on the default output WMMA route.

Pool capacities round up to 512 rows, preserving the historical 8192-row floor.
Explicit T above 8192 must be a multiple of 32; T8224 is supported. All automatic
T routes price the simultaneous native pools in UMA and GTT admission, including
optional HC normalized16 (about 161 MiB at T8192), MoE A16/DA16 (140 MiB),
HC packs, QSA descriptors/tables/maxima, and pinned aliases. Explicit tiled routes
must supply `--known-prefix-host-headroom-bytes` covering the reported native
host and device bytes. Zero or otherwise insufficient headroom is refused, including
under `--baseline`: baseline does not restore the old explicit-route acceptance
because these pools are reserved regardless of bundle switches. These conservative
reservations can lower the admitted T even below the T16384 prompt threshold.
At 131,072 and 262,143 real-text tokens the default admits automatic T16384, and
with `STRIX_QPF2K_T16K=0` it admits T8192 as before, with no fallback.
Setup growth drains old scratch readers before replacement; admission prices
one additional largest-pool allocation for the replacement peak. Larger MTP
group owners are included in explicit-route pool sizing. Execution never resizes these pools. Optional QSA
stage allocation failure, compact-policy or capacity mismatch declines to the
per-group path before any stage reader is submitted. Tail owners retain the
shared high-water strides.

Eager loading can increase resident code-object memory; the amount depends on
the runtime and loaded kernels and is not a fixed workspace saving. Record it
with process startup memory and wall time. Early setup adds no image allocation.

Automatic index batching yields to explicit index rows OFF, index shape and
side-stream mask selection. With batching OFF, historical mask-bit scheduling
and shape controls apply. Zero-leading values consistently disable exact boolean
switches. T16384 and index batching are excluded from session numerical identity,
as are the other exact items; physical arena identities still describe storage.

`/v1/capabilities` and HTTP generation statistics report `prefill_exact_items`
separately from arithmetic identity: early setup, automatic T16384 and compact
images are excluded on HTTP; index batching and low-band report their policy
and route guard, eager loading reports the applied HIP policy, and the
unconditional PLE acceptance fix is disclosed. `--print-effective-config` also
reports `hc_lowband_policy` and `hc_lowband_route: "exact-fp16-output-only"`;
the resolved policy can be nonzero while inactive on the default output WMMA
route. It is not a kernel-launch witness.
`index_proj_wmma` stays opt-in outside READY and is excluded from MTP and nested
scheduling whenever its fast QSA component is selected.

The PLE fix accepts the ordered deferred tail after independent row-0
consumption. The previous path re-gathered the tail inline; both copy the same
bytes. Every staged row ID, including row 0, remains checked before acceptance.
Recorded native local-CI results and open, nonblocking gates are listed
in [bundle qualification](engine/prefill/hc-output-wmma-qualification.md#bundle-local-ci-evidence).

<a id="qwen-moe-compressed-planes"></a>

### MoE prepared Q4_K direct-B candidate

**Engine:** `qwen`. **Control:** `STRIX_QPF2K_MOE_DIRECT_B=1`.
**Default:** OFF. **Status:** FAST-class candidate (gate v2 pending); not an all-on lever in its losing regime.
No measured speedup is claimed. Integrated one-node device checks of the all-on composition: with the other all-on
levers, the greedy IDs equal EXACT at 2K and 8K prompt tokens but differ at 32.5K (removing this lever alone restores
them), and prefill is slower with it (8K: 1,618 tok/s with, 1,857 without; 32.5K: 1,419 with, 1,683 without), so the
catalogue states class fast with its losing band 8,192-32,768 prompt tokens.

The host selector admits paired local Q4_K routed gate/up tensors for full-row
fast FP16 CLI prefill at T4096/T8192, effective tunes 80/82/88, core=0 and SMALL=0.
DA16 retains its existing last-arrival conversion and down kernels. Q5_K gate/up,
Q5_1 down, mixed or missing pairs, non-covered prompt tails, other schedules,
MTP, HTTP, caches, sessions, rotary extensions and the BF16 route-dot candidate
retain their existing execution. Invalid switch values decline by name. When requested,
inspection reports requested/effective/reason, prepared bytes and layout version without
performing device work. Execution receipts report actual engaged/declined calls;
these are host launch witnesses, including capture entries, rather than GPU completions.

Setup uses the loader's verified model hash and retained original source snapshot.
Only admitted tensors receive one final packed allocation each, through bounded
slabs; source snapshots are checked before and after setup. Prepared owners live
with the model binding. Original weights remain available to decode and fallback
readers. The additional packed allocation bytes and bounded staging are charged
in prefill admission; no context or slot reduction finances this candidate.

Units are ordered `[expert][output/16][K/256]`. Version 1 preserves these byte maps:

| Format | Unit byte map (half-open offsets) | Unit bytes | Repack staging ceiling |
|---|---|---|---|
| Q4_K | headers `[0,256)`, low-code planes `[256,2304)` | 2304 | 297216 |
| Q5_K | headers `[0,256)`, high plane `[256,768)`, low-code planes `[768,2816)` | 2816 | 363264 |
| Q5_1 | K32 headers `[0,512)`, high planes `[512,1024)`, low-code planes `[1024,3072)` | 3072 | 396288 |

The Q5 formats retain preparation APIs but have no direct-B consumer. Each of eight
low-code planes covers a natural K32 group, with adjacent codes in low/high nibbles.
Headers and high bits are preserved. Asset SHA-256 includes layout version, verified
full model hash, tensor index/offset, format, role and geometry; paths and pointers
are excluded. Failed setup destroys unpublished allocations.

A CTA covers 128 gate/up outputs and 64 or 128 CSR assignments. At tunes 80/88,
eight waves each own a paired output16 tile and four row16 accumulator pairs.
Tune 82 uses sixteen waves, with separate gate and up waves each owning an
output16 tile and eight row16 accumulators. Each decoded B fragment still serves
the entire batch of up to 128 rows. Two compressed K64 register
slots provide one K64 of lookahead and retain the superblock header. The certified
fast path constructs FP16 subnormal pairs directly from adjacent low/high nibbles,
using eight byte permutations per K16 plane. At tunes 80/88, `permlanex16`
exchanges replicate gate/up operands. At tune 82, the two lane halves decode
different adjacent K16 planes of the same matrix, then `permlanex16` exchanges
replicate both FP16 fragments. Each pair needs one decode instruction sequence;
the two planes execute in ascending K order. After accumulation, its up waves pass
two row16 tiles at a time through the same 16 KiB used for A staging; gate waves
retain the fused epilogue. Eight CTA barriers protect this reuse for a full batch,
without increasing LDS. DPP row-XOR reductions preserve the maxima sequence.
Compiler barriers keep each A fragment beside its WMMA calls.
Each output retains ascending four K16 WMMA calls per
K64 step, zero accumulator initialization and the incumbent unscale, SiLU `expf`,
status writes, maxima reduction order and atomic updates. The existing affine
certificate selects the existing fast conversion; rejected blocks use the existing
FP32-FMA then FP16 conversion.
There is no integer WMMA or split-K.

Compiler inspection on CPU for gfx1151 with AMD Clang 22, strict repository arithmetic
flags and linked device libraries reports:

| Effective tune | Threads | Direct-B VGPR, plain / DA16 | LDS bytes, plain / DA16 | Compiler waves/SIMD | Scratch/spills |
|---|---|---|---|---|---|
| 80 or 88 | 256 | 147 / 147 | 8960 / 9220 | 9 | 0 |
| 82 | 512 | 141 / 141 | 17920 / 18436 | 10 | 0 |

The production DA16 header-reuse gate/up kernel uses 163/143/184 VGPR and
47108/57348/41988 LDS bytes for tunes 80/82/88 respectively, with compiler
occupancy bounds of 4/8/6 waves per SIMD and zero scratch.
Runtime admission requires at most 160 VGPR, 20000 LDS bytes and zero scratch.
Compiler occupancy is a resource bound. Splitting tune 82 halves each thread's
accumulator storage and halves its A staging trips. Adjacent-plane sharing halves
the wave's decode sequences while adding lossless register exchanges. The expected
benefit is lower decode instruction pressure with small accumulator sets; the costs
are the exchanges, duplicate compressed loads, repeated A operand reads and the
epilogue rendezvous. Each decoded fragment retains full batch-128 reuse.
Native occupancy, byte gates and latency for the revised tune 82 remain pending;
resource reductions do not establish a speedup. OFF preserves existing loading and launches.

CPU tests cover inverse bytes, independent header/code oracles, all lane/K-plane
code-word coordinates, asset identities, paired tensor selection and policy declines.
The native `direct-b` fixture compares every output byte, status and maximum against
the incumbent at T4096/T8192, with randomized/adversarial weights, certificate pass
and fail blocks, signed zero, subnormals, ties, masked rows and CSR tails, with and
without DA16. Its fragment oracle checks both gate/up and adjacent-plane exchanges,
including the first-mismatch coordinates under a deliberate nibble fault. The
adjacent-plane native gates remain pending. Full model token,
logit/state and complete-workload gates remain required before qualification.

Build the CPU fixtures with `cmake --build BUILD --target strix-qwen-moe-prepared-tests
strix-qwen-effective-config-tests`. For native fixtures configure HIP, testing,
`STRIX_BUILD_EXPERIMENTAL_Q4K_A8_PROBE=ON` and `STRIX_HIP_ARCHITECTURES=gfx1151`, then:

```sh
cmake --build BUILD_HIP --target strix-hip-moe-wmma-prefill-tests
BUILD_HIP/strix-hip-moe-wmma-prefill-tests prepared-layout
BUILD_HIP/strix-hip-moe-wmma-prefill-tests direct-b
BUILD_HIP/strix-hip-moe-wmma-prefill-tests direct-b-timing 15
```

Timing byte-checks the production `project_quantized_prefill_f16x_da16_mg` specialization
against direct-B at the resolved tune, including every output/status/maxima/CSR
byte and the complete DA16 image. Both timed kernels include last-CTA completion.
Arrival counters and maxima are reset before each launch, outside the interval.
Timing reports old/new/new/old interleaved medians, excluding setup, prologue,
down and merge. Report load-time repacking separately
and measure the complete routed layer before drawing a production conclusion.
`STRIX_INTPREFILL_RESOURCES=1` prints runtime resource/occupancy queries for execution.
Unset the direct-B variable or use `0` to turn the candidate off.

Implementation: [kernel](../src/hip_moe_direct_b.inc),
[prepared layout and identity](../src/qwen_moe_prepared.cpp),
[HIP setup owner](../src/hip_qwen_moe_prepared.cpp),
[host policy](../apps/qwen_moe_direct_b.hpp),
[native fixtures](../tests/hip_moe_direct_b_fixture.inc).

<a id="qwen-all-on-composition-profile"></a>

### Qwen all-on composition profile

**Engine:** `qwen`. **Control:** `STRIX_QWEN_ALLON`. **Default:** OFF.

`STRIX_QWEN_ALLON=1` (or `exact`) fills every exact opt-in lever of the generated table
(`engine/optimization-table.md`, section "Opt-in levers") that is still unset; `STRIX_QWEN_ALLON=fast` also fills
the FAST levers. An explicit per-lever value wins, `STRIX_BASELINE=1` vetoes the profile, and any other value of the
switch stops the process at start. The levers keep their own admission and decline notices, so the profile never forces
a route a lever does not admit. TILE64 (instead of the tier split), tier mode 2 (instead of mode 1), the SCHED bit 64 side
fork, the union cap and the build-time DPP reductions replace or depend on other choices and are separate arms.
`--print-effective-config` ends the prefill block with an `allon` object (mode, one entry per lever with its resolved value
and class). Test plan and lever census: [all-on guide](models/qwen3.8/allon.md).

### DeepSeek V4.1 group prefill under the FAST profile

**Engine:** `deepseek`. **Control:** `STRIX_SERVE_PREFILL_GROUP=auto|0`. **Default:** auto, also under `STRIX_DS41_FAST_PREFILL=1` and each single FAST lever (`strix::ds41::kGroupFastQualified`; `false` restores "FAST groups only with an explicit auto", reason `pending-group-fast-identity`).

Several short waiting prompts run as one device prefill pass under the FAST levers. Each member keeps its solo arithmetic: a shared route plan (`include/strix/prefill_dense_plan.hpp`, `include/strix/ds41_dense_plan.hpp`) gives every projection site's route (batch / exact dense / FAST dense) and K split from the member's own rows, split and cone; members group only with equal plans, and the pass pins the exact dense kernels where the members' route is exact (the FAST dense 128-row threshold never sees the summed rows). Flash attention runs on per-member BF16 mirrors. Still solo: the FP16 hipBLASLt backend (`fp16-solver-geometry-unpinned`) and diagnostic outputs (`diagnostic-output-not-segmented`).
- **Off switch:** `STRIX_SERVE_PREFILL_GROUP=0`
- **Exactness evidence:** pair runs, same eight prompts solo (one at a time) and grouped in one server: every member's logits and exported-state hashes equal its solo run on both ranks, under exact (solo hashes equal to the previous main), the FAST profile, FAST_DENSE, FAST_MOE, FAST_ATTN=2, and the FAST profile with `STRIX_DS41_FAST_DENSE_MIN_ROWS=64` (groups of 125 rows across the threshold).
- **Measured gain:** FAST profile, eight requests x 256 tokens: whole run 99.9 -> 102.7 tok/s (+2.8 %), admission 1,428 -> 865 ms; four requests about +1 % (noisy).

### Qwen 27B exact tensor-parallel decode over two nodes

**Engine:** `qwen35` (HIP, IU4 dense). **Control:** `--tp-rank 0|1` on both ranks (`--tp-transport`, `--tp-rates`,
`--tp-trip-us`, `--tp-force`); levers `STRIX_TP_F16_GATHER` and `STRIX_TP_SPLIT_DRAFT` (default on). **Default:** off
(one node) unless `--tp-rank` is given; with it, the shared split planner (`include/strix/pair/split_plan.hpp`) keeps the
decode on one node when the group does not win (unless `--tp-force`).

Each rank loads the model and prefills alone (replicated, same bits), then decodes its column / head shares
(`core::dense_iu4::run_cols`, `include/strix/pair/column_split.hpp`, `tp_layout.hpp`) with exact joins: all-gathers and a
split argmax. FP16 gathers feed the IU4 activation rows, whose first operation is the same FP16 conversion, and the
MTP drafter is split by the trunk's shares. The verify-window costs are the compiled table on every rank, so both ranks
choose the same windows (labelled `table (forced: ranks must agree)`); an explicit `--spec-costs calibrated|learned`
with `--tp-rank` is refused. Per-rank read rates come from the topology declaration (`memory_gbytes_ps` of both nodes,
`--topology FILE --node ID` or `STRIX_TOPOLOGY`) or `--tp-rates`; there is no compiled default. The trip cost is
measured at start-up over the gather form the decode runs (`include/strix/dist/link_cost.hpp` measure + agree, both
ranks hold the same bits; `include/strix/pair/tp_inputs.hpp`); `--tp-trip-us` overrides only its latency. The gather
binding is shared (`include/strix/pair/gather_link.hpp`, HIP side `src/xport/tp_gather_hip.hpp`), as are the join and
split-argmax kernels (`src/core/tp_join.hpp`). The run's `tp link:` line splits the pass into `link` (host time in the
exchange; the staged route does not wait for the stream first, the Communicator orders its copy after the producer)
and `rest`. A vocabulary head that cannot be split (not IU4, or V not a multiple of 64) runs replicated on every rank,
in the drafter as in the target (`include/strix/pair/tp_layout.hpp` head_columns).
`STRIX_TP_CHANNEL` (default on; `=0` restores the staged route) carries the in-token gathers on the shared device-waited channel
(`src/xport/channel_communicator.hpp` over `xport::Channel<tp_gather::Traits>`, `src/xport/tp_gather_traits.hpp`,
HIP operations `src/xport/hip_channel_runtime.hpp`): a copy kernel publishes this rank's share, the progress thread
runs the wire, the stream waits on the receive flag, and the host never waits per gather. Same bytes, same slots, same
stream order and join kernels; `STRIX_TP_XPORT_*` tunes the channel
(depth, progress CPU, timeout). The run ends by draining the channel, which checks the last messages (deferred
integrity check): a failure ends the run with an error before any result is printed.
- **Off switch:** omit `--tp-rank`; `STRIX_TP_F16_GATHER=0` / `STRIX_TP_SPLIT_DRAFT=0` for the levers;
  `STRIX_TP_CHANNEL=0` for the staged route.
- **Exactness evidence:** generated ids equal the one-node plain reference over 1,200 tokens (code prompt) with the
  levers on and off, and over 200 plain tokens. The one-node dense IU4 kernels compile to the same ISA as before; only
  the column-share kernel is new.
- **Measured gain:** two Strix Halo nodes over USB4, EXACT, code prompt, 1,200 tokens with MTP speculation: one node
  46.76 / 46.68 tok/s, tensor parallel 58.50 tok/s in the same run (+25 %). Channel route, same prompt and length,
  ABA in one run each: one node 46.77 / 46.69 tok/s vs channel 65.38 tok/s (x1.40); staged 58.26 / 58.25 tok/s vs
  channel 65.28 tok/s (+12.1 %); generated ids equal the one-node reference on all six arms.

### Qwen 27B pair prefill: decode relay to one node

**Engine:** `qwen35` (HIP, pair layer split app `strix-hip-qwen35-pair`). **Control:** `STRIX_PAIR_DECODE_RELAY`.
**Default:** on. With every node's memory declared, the shared chain planner may choose a decoder that holds the whole
model; after the layered prefill each stage's layer state moves to it once and it decodes alone (a layer split only
serialises one-row decode). Undeclared memory or no fitting decoder keeps the layer-owned decode.
- **Off switch:** `STRIX_PAIR_DECODE_RELAY=0`.
- **Exactness evidence:** two gfx1151 nodes, USB4, 8,192-token prompt, `--wide 512 --gen 32`, same binary on both
  ranks: the 32 generated ids are equal with the relay, with the layer-owned decode, and to the one-node reference.
  Placement `relay to b`, state 345.9 MB per stage in 32 layer messages, ~115-120 ms once.
- **Measured gain:** decode 80.03 -> 75.76 ms/token (12.49 -> 13.20 tok/s, +5.7 %); prefill unchanged (1,201 vs 1,213
  tok/s warm). The one-time state move costs about as much as 28 decoded tokens.

<a id="hy4-rows-expert-union"></a>

## Hy4-flash verify rows: routed experts of the window read once

**Engine:** `hy4`. **Control:** `STRIX_HY4_ROWS_EXPERT_UNION`. **Default:** on.

A speculative verify window of R rows (R <= 8) runs the step's stages over all rows in one pass; its routed experts
read each row's 16 experts separately, so the per-row cost of a window was one more row of expert weights (~14 ms per
row on one node). The window's experts now go through the union rows form of the shared Q4_K x A8 MoE family: the
distinct experts of the window are listed once, each is read once, and the rows that chose it are computed one after
another with the single-row instruction sequence.

- **Preconditions:** Hy4-flash verify rows (`strix-hy4-rows`, the speculative decode path), top-16 of 512 experts, Q4_K
  gate / up with a K-quant down (the C1 envelope of the family).
- **Exactness evidence:** Bitwise by construction; on device, rows logits equal the step's logits for 30 / 30 rows
  (R = 1 / 2 / 4 / 8, per-row and union arms), and speculative decode ids equal plain greedy ids (300 ids, code and prose).
- **Off switch:** `STRIX_HY4_ROWS_EXPERT_UNION=0` keeps the per-row expert loop.
- **Measured gain:** One node, verify window, 10-rep alternated medians: R2 73.7 -> 68.7 ms, R4 111.1 -> 91.6 ms, R8
  187.3 -> 137.5 ms. Speculative decode with the shared copy proposer, 300 ids, code prompt: plain 16.65 -> 20.16 tok/s
  (E 1.37 tokens per pass); prose: no proposals, 17.06 -> 17.06 tok/s.
- **Implementation / evidence:** [union form](../src/hip_moe_q4k_a8_probe.hip), [plan](../include/strix/moe/expert_union.hpp), [binding](../src/hy4/hip/hy4_hip_rows.inc)

<a id="hy4-pf-store-epilogue"></a>

## Hy4-flash prompt windows: bf16 epilogue in the producers' store

The rank and HTTP entry points share the explicit profile option parser. `--prompt-rows=N` and `--head-q8=0|1`
also accept a separate argument for the value. Both entry points reject malformed values before model load.

**Engine:** `hy4`. **Control:** `STRIX_HY4_PF_STORE_EPILOGUE`. **Default:** on.

The windowed prompt (`--prompt-rows`) ran a separate `glu::launch_epilogue<Round::bf16>` pass over every Q8_0 Linear
output and over the routed experts' FP32 raw slot dots. The shared producers now apply the same function to the same
FP32 value in their store: the q8a8 dense core (`View::round_bf16` / `View::bias` select the `kernel_linear` entry; the
plain kernel is unchanged; with K parts the epilogue runs on the last part only, on the full sum) and the K-quant
envelope of the known-rows MoE down (`PrefillRows::rawdots_bf16`).

- **Preconditions:** Hy4-flash windowed prompt; q8a8 dense calls with batch <= 1 outside the operand-image form; the
  K-quant envelope of the known-rows down. Other forms refuse the flag (and keep the separate pass).
- **Exactness evidence:** Same bits by construction (same function on the same register value); the unbiased bf16
  epilogue is idempotent over all 2^32 FP32 patterns (host test `tests/ops_rope_glu_host_tests.cpp`); one node, 4096
  tokens: last-position logits digest a0db1a8a45606112 and last generated position digest equal with the lever on,
  off and on the parent commit.
- **Off switch:** `STRIX_HY4_PF_STORE_EPILOGUE=0` keeps the separate epilogue passes.
- **Measured gain:** One node, 4096-token bench prompt (a ~66-token sequence repeated), 2048-row windows, alternated
  A-B / B-A: warm prompt 7,680 / 7,694 ms -> 7,307 / 7,409 ms (-4.3 %), cold 7,879 / 7,942 -> 7,593 / 7,557 ms (-4.2 %).
- **Implementation / evidence:** [dense core](../src/core/f16_dense_q8a8.hpp), [known-rows down](../src/hip_moe_q4k_a8_known_rows.hip), [binding](../src/hy4/hip/hy4_hip_forward.hip)

### Hy4-flash exact tensor-parallel decode over two nodes

**Engine:** `hy4` (HIP). **Control:** `--tp-rank 0|1` on both ranks of `strix-hy4-rank` (`--tp-rates A,B` required,
`--tp-transport`, `--tp-trip-us`, `--tp-force`; needs `--prompt-rows`). **Default:** off (one node) unless `--tp-rank`
is given; with it, the shared split planner (`include/strix/pair/split_plan.hpp`, the decode pass described as stages
by `include/strix/hy4/tp_layout.hpp` decode_stages) keeps the decode on one node when the group does not win (unless
`--tp-force`).

Each rank loads the whole pack and prefills alone (replicated, same bits). From the first decode step
(`Forward::enable_tp`), each rank computes its share and the shared pair gather (`include/strix/pair/gather_link.hpp`,
HIP side `src/xport/tp_gather_hip.hpp`) swaps the halves: attention by heads (gate, q_b, rope, K_b, the query image, the
sparse flash as one 16-head tile per rank on indexed layers or one of the two 32-head groups on sliding layers, V_b,
the gate; then o joined), o_proj by output rows, the layer-0 FFN by rows, the routed experts by slot (A8 probe / down
over 8 of the 16 slots at the rank's ids) with the shared expert's gate/up rows in the same join, the head by
vocabulary rows. Router, latent down / up, the shared down projection, hyper-connection sites, norms, Engram, the
indexer and the greedy pick stay replicated. The shares are written where `tp_layout.hpp` places them, so the gathered
buffer is the one-node buffer (no join pass): 128 gathers per token. Every split output is a whole per-head / per-row /
per-slot result of the same kernel and the combine runs over all 16 slot rows in slot order.
- **Off switch:** omit `--tp-rank`.
- **Exactness evidence:** generated ids equal the one-node run on both ranks (300 of 300 and 128 of 128, 1024-token
  prompt); host test `tests/hy4_tp_layout_tests.cpp` (shares tile, the MoE join leaves the slot rows contiguous, the
  planner's joins equal the step's gathers).
- **Measured:** one node | pair | one node: 16.52 | 19.92 | 16.51 tok/s (host-staged gather route, +21 %).

<a id="inkling2-moe-w4a4"></a>

## Inkling 2 Mini prompt prefill: W4A4 experts (FAST)

**Engine:** `inkling2-mini` (CUDA sm_120). **Control:** lever `inkling2-mini-moe-w4a4@1`, `STRIX_INK_MOE_W4A4`.
**Default:** off; opt in with `STRIX_INK_MOE_W4A4=1` under `--profile fast` (the EXACT profile refuses it).

Multi-row prompt-prefill chunks run the NVFP4 expert layers through the shared grouped W4A4 operand class
(`moe_core/grouped_w4a4.hpp`, identity `grouped-nvfp4-w4a4-f32-v1`): the activations are quantised once per projection
input by the family NVFP4 rule and the tile uses the block-scaled FP4 MMA on the weights as stored. MXFP8 layers,
decode, verify and one-row calls keep the BF16 tile. The CLI, the step-program loader (default route for
`--generate >= 2`) and the serve route resolve the lever through the same profile table; the receipt names it.

- **Preconditions:** CUDA sm_120, NVFP4 expert layers, multi-row prefill chunks. On HIP only the TURBO cell runs
  ([iu4](#inkling2-moe-iu4-turbo)).
- **Exactness evidence:** bit-changing by design (FAST). Gate not run: the lever stays opt-in until the FAST gate
  (prefill regime, routes replayed) passes.
- **Off switch:** `STRIX_INK_MOE_W4A4=0`, or any profile other than `fast` / `turbo`.
- **Measured gain:** not measured on this tree.

<a id="inkling2-moe-iu4-turbo"></a>

## Inkling 2 Mini prompt prefill: rotated integer A4W4 experts (TURBO, HIP)

**Engine:** `inkling2-mini` (HIP gfx1151). **Control:** TURBO cell `iu4` of lever `inkling2-mini-moe-w4a4@1`,
`STRIX_INK_MOE_W4A4`. **Default:** on under `--profile turbo` for prompts of 1,143..32,760 tokens on gfx1151, in the
CLI and in `strix-serve` (same resolver, same rows); off in every other profile and regime.

Multi-row prompt-prefill chunks of every expert layer run the shared rotated integer class
(`moe_core/grouped_iu4a4.hpp`, identity `grouped-iu4a4-rot-v1`): rotated 4-bit images of both expert projections are
built once at load (13.00 GB at Inkling 2 Mini shapes), tokens and the SwiGLU output are quantised per row, and the
grouped GEMM runs the integer WMMA. Decode, one-row calls, other devices and prompt sizes outside the rows keep the
BF16 tile; CUDA declines the class.

- **Preconditions:** HIP gfx1151, `--profile turbo`, a prompt inside a ladder row (1,143..4,306 tokens x1.117; 4,307..8,236 tokens x1.091;
  8,237..32,760 tokens x1.068). The route line `strix-ladder/v1 inkling2-mini-moe-w4a4@1 ...` names the row.
  The rows are band receipts bound to the run's own execution (backend, device product, prompt, context capacity,
  prefill chunk; one spelling for the CLI, the gate and the server): a run whose execution is not known, and the
  narrow-experts image (`STRIX_MOE_EXPERTS_NVFP4=1`), keep the BF16 tile.
- **Quality (TURBO, declared):** gate v2, prefill regime, 16 held-out prose windows (1,008 rows, routes replayed),
  against the BF16 tile of the same engine: KL 0.0179, top-1 0.9296, dNLL +0.0035, free route-flip ratio 5.55. It
  does not pass the FAST gate (top-1, windows, flip ratio), so it is a TURBO cell only. Gate re-score pending: the dumps of these 16 windows were not kept, so the current gate cannot re-run this receipt; the iu4 prefill windows must be dumped again, including prompts of 1,143..4,306 tokens. The 1,143..4,306-token band reuses this gate: no window of that length is known to be in it.
- **Off switch:** `STRIX_INK_MOE_W4A4=0`, or any profile other than `turbo`.
- **Measured gain (TURBO over EXACT, prompt prefill, one gfx1151 node, kernel 7.4.0-rc1, default power, load below 3,
  one binary, medians):**

| Prompt | CLI EXACT | CLI TURBO | Served EXACT | Served TURBO |
| --- | --- | --- | --- | --- |
| 4K (4,309 / 4,307 tokens) | 2,129 tok/s | 2,387 tok/s (x1.121) | 2,071 tok/s | 2,313 tok/s (x1.117) |
| 8K (8,236 / 8,234 tokens) | 2,181 tok/s | 2,380 tok/s (x1.092) | 2,037 tok/s | 2,229 tok/s (x1.094) |
| 32K (32,760 / 32,758 tokens) | 1,939 tok/s | 2,072 tok/s (x1.069) | 1,890 tok/s | 2,053 tok/s (x1.086) |

<a id="hip-bf16-compact-narrow"></a>

## HIP compact WMMA for narrow BF16 projections

**Status** · explicit option, device ticket pending.
`STRIX_INKLING2_HIP_ATTN_PREP_COMPACT=1` selects `Bf16RowsSchedule::compact_narrow` in the
shared HIP BF16 rows dispatcher for eligible resident attention preparation projections.
Two wave32 waves cover 32 rows and up to 32 outputs with 5,120 bytes of LDS.
The FP32 activation staging, BF16 weights, ascending K16 WMMA chain and selected rounding store
give the same arithmetic as the incumbent WMMA route. The compact schedule requires more than
16 rows, contiguous aligned weights, disjoint output ranges and a representable grid.
Short rows and admitted operand-image launches keep their own schedules.
A mixed FP32 projection group can cost one extra launch. Native identity and timing are pending.
Leave the variable unset or set it to `0` in a fresh process to use the default.

<a id="hip-moe-route-wave-grid"></a>

## HIP checked MoE router with four rows per block

**Status** · explicit option, device ticket pending.
`STRIX_MOE_ROUTE_WAVE_GRID=1` binds the shared four-wave32 launch to the Inkling resident
checked router for calls of at least four rows. Each wave owns its LDS row and keeps the
same selection, tie break, FP32 renormalization and failure status. Fewer than four rows use the
one-wave launch. The launch reduces the number of blocks from one per row to one per four rows
without changing the downstream expert grouping. Native identity and timing are pending.
Leave the variable unset or set it to `0` in a fresh process to use the default.

| Model | HIP compact BF16 projections | HIP checked MoE route grid |
| --- | --- | --- |
| Inkling 2 Mini | Explicit resident HIP option | Explicit resident HIP option |
| Qwen3.8 Flash Next | No binding | No binding |
| Qwen3.8-27B | No binding | No binding |
| DeepSeek V4.1 Flash | No binding | No binding |
| GLM-5.3 Flash | No binding | No binding |
| MiniMax M3.1 Flash | No binding | No binding |
| Hy4 Flash | No binding | No binding |
| Nemotron 3.5 Bolt E4B | No binding | No binding |

<a id="iu4-short-wave-quantiser"></a>

## HIP IU4 activation quantisation with eight row owners

`QuantiseSchedule::wave_rows` in `src/core/iu4a4_dense.hpp` lets each wave own one row of at most 3,072 inputs.
The shared CTA form handles wider rows. The row maximum and first nonfinite input use the same ordering as the
incumbent. The fixture checks activation codes, scales, bases and GEMM outputs against the host oracle, and
`--schedule-timing ROWS` compares the two schedules byte for byte at the Qwen4 35B-A3B row shapes. Engine callers
default to `QuantiseSchedule::by_width`: one wave per row for rows of at most 512 inputs (MoE expert h rows), the CTA
form above. On gfx1151 the quantiser alone takes 0.671 ms instead of 1.989 ms for 65,536 rows of 512 inputs; rows of
2,048 inputs keep the CTA form (0.377 ms), where one wave per row measured 0.912 ms. Integrated prefill timing is
pending. Pass `QuantiseSchedule::incumbent` to restore the CTA form.

<a id="cuda-wr1-programmatic-edges"></a>

## CUDA WR1 programmatic edges

CUDA WR1 recipe callers can opt into programmatic edges by passing `early_launch=true` to `wr1::Bindings`.
Only the three dense leaves and RMS can accept those edges. Each waits before reading predecessor output or
writing global memory. The host fixture checks the edge contract. The source compared unchanged SASS for 107
functions. The native fixture compares completion and programmatic graphs at widths 1, 2, 4, 8 and 16.
Existing callers use completion edges. Native graph verification and timing are pending.

| Model | HIP held-back chunk | HIP IU4 wave rows | CUDA WR1 edges |
| --- | --- | --- | --- |
| Inkling 2 Mini | Explicit, HIP HTTP EXACT | Shared core option | Shared recipe option |
| Qwen3.8 Flash Next | No binding | Shared core option | Shared recipe option |
| Qwen3.8-27B | No binding | Shared core option | Shared recipe option |
| DeepSeek V4.1 Flash | No binding | Shared core option | Shared recipe option |
| GLM-5.3 Flash | No binding | Shared core option | Shared recipe option |
| MiniMax M3.1 Flash | No binding | Shared core option | Shared recipe option |
| Hy4 Flash | No binding | Shared core option | Shared recipe option |
| Nemotron 3.5 Bolt E4B | No binding | Shared core option | Shared recipe option |

The shared options have no model binding in this change.

## CUDA wide projection and plan probes

`STRIX_MOE_PREFILL_CSR_PUBLISH=1` publishes descriptors and combine indices in the packed planner's scatter pass.
The experimental arm also applies to CUDA windows wider than a descriptor. The router and the expert-major
permutation are the same in both arms.

`STRIX_CUDA_GQA_WIDE_PROJECTION_BATCH=1` lets wide native FP8 projections that consume one activation image use a
shared launch. Each member keeps its own K partitions and output. A member bound to the row-band algorithm declines
the split-K batch. `STRIX_CUDA_GQA_PROJECTION_TRACE=1` records admitted batches.

`STRIX_CUDA_PAGED_QKV_PROBE=1` permits chained draft/verify for explicitly selected compressed CUDA paged KV when
the canonical row-split workspace is bound. This probe is for device qualification. The runtime keeps the user-selected
precision and records the admitted format. All three controls default to off.

<a id="inkling2-moe-shift-decode"></a>

## Inkling 2 Mini CUDA expert tile: exact NVFP4 shift decode

**Engine:** `inkling2-mini` (CUDA). **Control:** `STRIX_INK_MOE_SHIFT_DECODE`. **Default:** on.

The grouped expert tile decodes NVFP4 weights with the shared exponent-shift decode trait
(`grouped_microscaled::Decode::shift`) instead of the reference table decode. Same bits either way.

- **Exactness evidence:** bitwise by construction (shared trait host test); on device, 4K prompt prefill logits and
  16 greedy ids byte-equal reference vs shift.
- **Off switch:** `STRIX_INK_MOE_SHIFT_DECODE=0` restores the reference decode.
- **Measured gain:** not measured on this tree.

<a id="inkling2-moe-tall"></a>

## Inkling 2 Mini CUDA expert tile: exact tall slab schedule

**Engine:** `inkling2-mini` (CUDA). **Control:** `STRIX_INK_MOE_TALL`. **Default:** on.

The grouped expert projection takes the shared tall slab schedule (`grouped_microscaled::Schedule::automatic`, plan
`src/moe_core/grouped_tall_plan.hpp`): 128-row CTAs, activations and raw weight codes staged by asynchronous copies in a
ring, the weight slab decoded once per CTA and stage into a BF16 slab shared by every M warp, one barrier per stage.
Shapes it does not take run the staged tile. Same bits either way.

- **Exactness evidence:** EXACT schedule change (same MMA chain per output, same fragment positions); host simulation of
  the plan maps and ring schedule; device fixture: every tall form bitwise the staged tile. Model identity: pending
  the RTX ticket.
- **Off switch:** `STRIX_INK_MOE_TALL=0` restores the staged K16 tile.
- **Measured gain:** not measured on this tree.

<a id="inkling2-latency-forms"></a>

## Inkling 2 Mini CUDA step program: exact R1 latency forms

**Engine:** `inkling2-mini` (CUDA step program). **Control:** `--latency-forms[=mix|moe|batch|b3|ctl]`, `--no-latency-forms`.
**Default:** `mix` (tiled bank readout and controller output split) plus the one-row controller tail in two launches
(norms + down, then gate pair + controller + final norm); `--latency-forms=mix` drops the tail; the packed MoE pipe
(`moe`) stays opt-in.

Controller tail receipt (RTX PRO CLI, 256 tokens, same binary, ids equal in every pair; fixture byte-identical to the
five-launch tail and the unsplit chain): EXACT code 97.4 -> 100.5 tok/s with speculation off (+3.2 %), 97.5 -> 100.2
with default speculation (+2.8 %); FAST code +2.6 % / +2.9 %; EXACT prose +2.8 %; 11.60 -> 9.59 us per controller.

The step program binds the shared exact R1 decode recipe leaves (`exec` CUDA decode catalogue) in place of the
incumbent leaves; the receipt names the bound forms.

The explicit `--latency-forms=batch` option adds the shared controller message-bank batch to `mix`.
`--latency-forms=b3` also combines eligible residual adds, bank readouts, and input norms in the shared row-owner launch.
Both options are pending native token and logit identity checks.

- **Exactness evidence:** EXACT schedule change; host test checks the program node list and edges; device identity
  (ids and logits vs the incumbent leaves) is part of the integration identity ticket.
- **Off switch:** `--no-latency-forms`.
- **Measured gain:** not measured on this tree.

<a id="inkling2-hip-bank-tail"></a>

## Inkling 2 Mini HIP decode: residual bank batch and R1 MoE tail

**Engine:** `inkling2-mini` (HIP resident decode). **Controls:** `STRIX_RESIDUAL_BANK_BATCH`, `STRIX_MOE_TAIL`.
**Default:** 1 each (EXACT, every profile).

- `STRIX_RESIDUAL_BANK_BATCH`: on one decode row, each pass 1-2 bank capture issues one shared
  `residual_mix::launch_bank_batch` over both cross-pass query tensors; each controller then runs
  `enqueue_low_rank_controller_tail` on its batched message row instead of its own readout.
- `STRIX_MOE_TAIL`: on the packed one-row MoE route the post-convolution and the BF16-rounded residual add run inside
  the R1 down-combine launch (`moe_core/r1_tail` `ConvResidualTail`, the same hook the CUDA step program offers).
- **Exactness evidence:** EXACT schedule change (same operands and arithmetic). One gfx1151 node, Inkling Mini EXACT B=1,
  127-id prompt: head `2019eacec5` vs this branch, 32-token logits (800,232 B) and ids EQUAL; levers off vs on EQUAL;
  128-token ids EQUAL; `strix-hip-inkling2-mini-verify-rows-test` packed and grouped PASS.
- **Off switch:** `STRIX_RESIDUAL_BANK_BATCH=0`, `STRIX_MOE_TAIL=0` (with both off the decode time returns to the head's).
- **Measured gain:** one gfx1151 node, B=1, 128 tokens, ABBA head/port/port/head: decode 4,336.9 / 4,335.1 ms -> 4,209.8 /
  4,214.4 ms (-2.9 %, 29.29 -> 30.15 tok/s); both levers off 4,339.5 ms.
- **CUDA (`STRIX_MOE_TAIL` only, default 1 since 11-30):** RTX PRO 6000 (522 W), Inkling Mini EXACT, 256 tokens, ABBA
  0/1/1/0, code (656-id prompt) and prose (42): ids EQUAL in all four cells. Plain decode (`--speculation off`) 100.2 ->
  102.5 tok/s code, 120.0 -> 122.1 prose; default drafter 176.8 -> 178.6 code, 116.0 -> 117.3 prose (+1..2 %).

<a id="inkling2-sp4t-head"></a>
## Inkling 2 Mini decode head: Strix pack SP4, fixed table (`strix.sp4t`)

**Engine:** `inkling2-mini` (HIP). **Control:** lever `inkling2-mini-lowbit-head@1` (`STRIX_INK_LOWBIT_HEAD=sp4t`, command
line and HIP server) or
`--qualify-decode-weights weights.head.sp4t@1`, with `STRIX_LOWBIT_PACK` naming a calibrated `strix.sp4t` pack.
**Default:** off in every tier; an explicit option runnable under `--profile fast` and `--profile turbo`.

**Shared home:** `Sp4Operand` of the shared small-M schedule (`src/core/f16_tile_gemm_small.hpp`, codes staged as exact
FP16 table values by `src/core/lowbit_f16_staging.hpp`, one FP32 multiplier per 32-weight group, the per-tensor power of
two applied at the store), dispatched by `enqueue_resident_q8_rows` (`src/core/resident_q8_rows.hpp`); storage identity
`strix.sp4t@1` and calibrated pack entries in `src/weight` (docs/engine/lowbit-calibration.md); policy
`weights.head.sp4t@1` in `include/strix/weight/levers.hpp`. Inkling binds the head arm only.

- **Exactness evidence:** bit-changing (lossy weights). With the lever unset, Inkling CLI and served token ids and logits
  equal origin/main (100 of 100 identity rows) and the incumbent gfx1151 ISA is identical (43 objects). The device SP4
  rows equal the host dequantised reference within the FP32 accumulation bound (worst 0.0032 of it) and are bitwise per
  row for 1 to 33 rows.
- **Quality (gate v2, decode, 39 held-out windows, 2,457 rows):** pooled KL 0.00067, top-1 0.994, dNLL -0.0002, route
  flips 0. FAST: one window fails dNLL by 0.00005 (prose-13) and one is unresolved (structured-14, top-1 0.905): not a
  FAST row. TURBO limits: 39 of 39 windows pass.
- **Measured gain:** CLI B=1, 512 steps, three interleaved rounds: 33.20 ms per step against 34.26 ms with the BF16 head
  (-3.1 %) and 35.28 ms with the q4_g64 head. Those timings compared small-M SP4 to q4_g64 on the large tile with no
  bound `lowbit_rows`. Served decode not measured: the arm is command line only.
- **Why no TURBO row yet:** the TURBO row carries q4 attention and a q4 head under a served receipt; replacing its head
  needs the combined arm gated, the SP4 arm served and a served receipt (widths 1, 8 and 16 at the time; the fixed SP4T image now serves every decode and verify width).
- **Off switch:** leave `STRIX_INK_LOWBIT_HEAD` unset.

| model | SP4 head |
|---|---|
| inkling2-mini | bound (HIP head, decode steps) |
| qwen3.8-flash-next, qwen3.8-27b, deepseek-v4.1-flash, glm-5.3-flash, minimax-m3.1-flash, hy4-flash, nemotron-3.5-bolt-e4b | not bound: the decode head has no calibrated pack path and no resident low-bit rows |

<a id="inkling2-sp4t-attention-head"></a>
## Inkling 2 Mini decode attention projections and head: Strix pack SP4, fixed table (`strix.sp4t`), with speculation

**Engine:** `inkling2-mini` (HIP). **Control:** `STRIX_INK_LOWBIT_HEAD=sp4t-attn` (command line and HIP server, `--profile
fast` / `turbo`) or `--qualify-decode-weights weights.attention_head.sp4t@1`, with
`STRIX_LOWBIT_PACK` naming a calibrated `strix.sp4t` pack of the attention query / key / value / output projections and
the head (`strix-lowbit-calib-pack`, one `--storage ROLE.weight=sp4` per role `attn.wq_du`, `attn.wk_dv`, `attn.wv_dv`,
`attn.wo_ud`, `llm.unembed`, `--table fixed --technique both --damp 0.1`).
**Default.** FAST (TURBO inherits; main decision 2026-12-05 after the v2 head-rescore gate v2 FAST PASS) uses the gated
pack on gfx1151 at 175–32,832 positions: the CLI for its one lane (prompt tokens plus generation budget), the HIP server
on its served CLI route at every slot count (one slot, explicit slots, automatic target), through its one-lane compact
leg. One fixed SP4 image serves every decode and verify width (fixed K order, so a lane's ids do not depend on the live
width); prompts read BF16. Off the served CLI route, outside the band or on another device the tier below loads, with a
`strix-ladder/v1` route line and a `strix-decline/v1` line. The head-only arm `sp4t` stays an explicit setting. Put `inkling2-mini-sp4t-attn.lowbit-pack` beside the checkpoint or set `STRIX_LOWBIT_PACK`
to its location. Both locations require pack identity `ede1ecc1ceb47a15013bb3b2364060a38311766a32c7a89f1f2b920ee44be5ef`.
The explicit decode qualification arm can select another pack. Prefill uses BF16. Speculative decode uses the same
weights for verification and ordinary decode.

**Shared home:** the grouped SP4 projections ([below](#shared-sp4t-grouped-projections)) and the SP4 head consumer
([above](#inkling2-sp4t-head)); policy `weights.attention_head.sp4t@1` in `include/strix/weight/levers.hpp`. Inkling binds
it in `src/inkling2/inkling2_mini_weight_options.hpp` (qualifiable policy), `src/inkling2/inkling2_mini_forward_backend.hpp`
(a dual image verifies on its low-bit copies, `kMiniMaxVerifyRows <= kMiniLowBitStepBand`) and
`apps/inkling2_mini_gpu_main.hpp` (a decode-only arm no longer declines speculation; the TURBO row still does).

- **Exactness evidence:** bit-changing (lossy weights). With the arm unset the incumbent gfx1151 ISA is identical (43
  objects) and the host suite passes (1065 of 1065). With the arm, speculative output equals plain decode on the same
  low-bit target (512 tokens, code and prose prompts; low-bit rows are bitwise per row across row counts).
- **Quality (gate v2, decode, 39 held-out windows, 2,457 rows, route replay, null-relative):** pooled KL 0.00207, top-1
  0.9813, dNLL -0.00014 (se 0.00149), route flip ratio 0.00; the prose, code and structured classes pass (final, 819
  rows each); 32 windows pass, 7 are unresolved (six on dNLL +0.0103 to +0.0149, under their fail bounds; one on top-1 0.921)
  and are cleared by their class, none fails: **FAST PASS**. By context band (13 windows, 819 rows each): 8K KL 0.00226 / dNLL +0.00013, 32K 0.00187 /
  +0.00027, 64K 0.00209 / -0.00081, all PASS.
- **Measured gain:** CLI B=1 under `--profile fast` (MTP), 1,024-token held-out prefixes, 512 tokens, two rounds, gfx1151
  with its bound `lowbit_rows` plan: code 18.55 -> 16.94 ms per token (+9.5 % tokens/s), prose 17.42 -> 16.16 ms
  (+7.8 %). Token ids equal the BF16 run on both prompts; MTP acceptance is unchanged (prose 429 / 437 both arms). The
  same arm without speculation decodes at 28.5 ms. The one-lane bands at 175–915 and 2,142–32,832 positions are default-on
  candidates for the integrated measurement. The CLI measured 1.04–1.20× at the new points, including 64.06 to
  74.13 tok/s at 8,320 positions. The pack's held-out gate scored 8K, 32K and 64K. Shorter contexts use that quality
  evidence provisionally.
- **Step widths:** every decode and verify width reads the low-bit image (the fixed SP4T image; earlier: 1 to 16). With only widths 1, 8 and 16 a
  lane switched between the low-bit and the BF16 image while the cohort grew and shrank, so its ids followed the
  arrival timing (lane 0 of eight requests differed from its lone run, two identical eight-request runs differed).
  Served on gfx1151 (8 slots, context 4096, 128 tokens): lane 0 of eight requests equals its lone run and two runs
  agree; two requests 34.28 -> 37.75 tokens/s, four 45.24 -> 47.14, eight-request pass 77.5 ms.
- **Off switch.** `STRIX_INK_LOWBIT_HEAD=0`.

| model | SP4 attention + head decode arm |
|---|---|
| inkling2-mini | HIP CLI and HTTP server (every slot count on the served CLI route) FAST default, TURBO inherits |
| qwen3.8-flash-next, qwen3.8-27b, deepseek-v4.1-flash, glm-5.3-flash, minimax-m3.1-flash, hy4-flash, nemotron-3.5-bolt-e4b | not bound: no resident low-bit attention route on the shared projection dispatch and no calibrated `strix.sp4t` pack |

<a id="inkling2-sp4t-attention-gate"></a>
## Inkling 2 Mini decode attention output gate: Strix pack SP4 (`strix.sp4t`) as a per-role gate storage

**Engine:** `inkling2-mini` (HIP). **Control:** `STRIX_INK_LOWBIT_HEAD=sp4t-attn-gate` (command line, `--profile fast` /
`turbo`) or `--qualify-decode-weights weights.attention_gate_head.sp4t@1`, with `STRIX_LOWBIT_PACK` naming a calibrated
`strix.sp4t` pack of `attn.wq_du`, `attn.wk_dv`, `attn.wv_dv`, `attn.wo_ud`, `attn.gate_attn` and `llm.unembed`
(`--technique both --damp 0.1`; the query input of the moments lists `gate_attn` as its second consumer).
**Default:** off in every tier; an explicit decode-only qualification arm.

**Shared home:** the load policy gains a per-role `gate` storage (`WeightLoadPolicy::gate`, `RoleStorage::gate`,
`WeightLoadPlan::gate_storage` in `include/strix/weight/levers.hpp`; `src/weight/resolve.cpp` requires a consumer for it).
Every existing policy resolves the gate as BF16 and prints an unchanged receipt; the new policy
`weights.attention_gate_head.sp4t@1` prints `gate strix.sp4t@1`. Inkling names its output gate as data (the
`gate_attn` suffix of its tensor map); the gate joins the grouped SP4 run of the query input (`{gate, k, v}`), while the
relative and sink projections stay BF16.

- **Exactness evidence:** bit-changing (lossy weights). Policies without a gate role are unchanged (host tests of the
  resolver, receipts and profile tables).
- **Calibration note:** moments are captured without the BF16 operand image (`src/inkling2/inkling2_mini_forward_backend.hpp`):
  the fused output gate stores the gated rows only as that image, so a long-prompt capture read an unwritten buffer.
- **Measured gain:** CLI B=1, one request, 255 tokens, gfx1151, tokens/s EXACT / `sp4t-attn` / `sp4t-attn-gate`: plain
  (context 660) 29.66 / 35.12 / 37.95 (-2.1 ms per token); DFlash code 64.79 / 52.78 / 72.37 (tokens per pass 5.67 /
  4.11 / 5.43); DFlash prose (context 1879) 32.45 / 40.84 / 45.71. Token ids are equal with and without DFlash.
- **Quality (gate v2, decode, 39 windows, head 64):** no verdict: the held-out check refuses four windows (code-04,
  code-10, structured-01, structured-13) where every label equals the top-1 of both arms. Without them (diagnostic, not a
  qualification): TURBO passes every class (replay KL 0.0037, top-1 0.978, dNLL +0.0028; free-running KL 0.0072) but code
  and structured fall to 693 rows (unresolved below 800); FAST fails six windows on dNLL (+0.017 to +0.030).
- **Off switch:** do not pass the qualification arm.

<a id="shared-sp4t-grouped-projections"></a>
## Grouped Strix pack SP4 resident projections (`strix.sp4t`)

**Engine:** shared (HIP). **Control:** a model's qualification arm `weights.attention_head.sp4t@1` with a calibrated
`strix.sp4t` pack (`STRIX_LOWBIT_PACK`). **Default:** inactive unless a model loads SP4 attention projections.

**Shared home:** `resident_q8_weight_projections_admitted` / `enqueue_resident_q8_weight_projections` (`src/core/resident_q8_rows.hpp`):
a run of `strix.sp4t` projections sharing one input (query, key and value of one visit) is one small-M
`gemm_sp4<Capacity>` launch, each projection scaled by its tensor's 2^base, admitted under the group-scale form only
(as the standalone SP4 entry). Policy `weights.attention_head.sp4t@1` (tagged attention roles and the head in
`strix.sp4t`) in `include/strix/weight/levers.hpp`.

- **Exactness evidence:** every row of the grouped launch equals the standalone SP4 entry bitwise (HIP fixture
  `strix-hip-sp4-rows-tests`, query / key / value widths 3072 / 1024 / 1024 by 2304 with distinct tensor bases, rows 1 to
  33; the FP32 sweep and folded forms are refused). Incumbent gfx1151 ISA identical (43 objects); the new
  `sp4_kernel<RowTiles, 10>` uses no scratch and no spill (VGPR 122 / 165, the counts of the one-projection kernel).
- **Gain:** enables SP4 attention projections at q4_g64 bytes; measured on the binding row (Inkling 2 Mini).
- **Off switch:** do not select an SP4 attention policy.

| model | SP4 grouped projections |
|---|---|
| inkling2-mini | bound (explicit decode-only arm, HIP) |
| qwen3.8-flash-next, qwen3.8-27b, deepseek-v4.1-flash, glm-5.3-flash, minimax-m3.1-flash, hy4-flash, nemotron-3.5-bolt-e4b | not bound: no calibrated `strix.sp4t` pack of their attention projections; reachable through `enqueue_resident_q8_weight_projections` on HIP (CUDA has no SP4 consumer) |

<a id="inkling2-served-chunk-ladder"></a>

## Inkling 2 Mini CUDA served prompt: chunk ladder and mixed-service pieces

**Engine:** `inkling2-mini` (CUDA server). **Control:** --prefill-rows N (one chunk, no ladder). **Default:** ON (CUDA server, every tier): implicit chunk = largest of 8192 / 2048 / 128 rows keeping the slot count of the 128-row chunk; a prompt beside a decoding lane runs 1024-row pieces (32-row cuts) with prompt share 0 (one decode round per piece); every served prompt row on the grouped prefill tile.

Without `--prefill-rows`, the CUDA server loads the command line's chunk (8192 rows) and keeps it only when its whole load (decoder, levers, slot plan, slots allocated) leaves the slot count of the incumbent 128-row chunk; otherwise it tries 2048 rows, then keeps 128 (one load transaction per candidate; a host bound from the incumbent's measured budget skips candidates that cannot reach it). The startup line names `prefill_chunk` and the free bytes the slot plan read. A prompt admitted while another lane decodes runs in pieces cut at 32-row steps (pieces of 1024 rows, a remainder of at most 32 rows rides with the last one), so no piece takes the short-row dense body or the one-row projected-bias call, and a decoding lane waits about one piece; alone, a prompt keeps its one tall call. Fixed, not priced: the shared gap pricing (CohortConfig::prompt_gap_ms) granted whole 8K calls on this route. Each piece carries prompt share 0: the planner owes no decode-only phase after a piece, since the CUDA prefill call is synchronous and the decoding lanes already ride every piece (q42 step trace: 9 pieces x 151.5 ms + 200.7 ms of decode riding them, 0 decode-only steps; share 1 added 102 decode-only steps, 1,143 ms).

- **Shared home:** include/strix/serve/prefill_chunk_fallback.hpp (serve::load_with_chunk_ladder); include/strix/serve/prompt_piece.hpp + src/serve/cohort_decode.cpp (PromptPieceRule, prompt_slice_decoding; serve::MixedServicePieces, the shared piece sizes kMixedServiceShortPieces / kMixedServiceLongPieces + mixed_service_piece_rows); engine binding src/inkling2/inkling2_mini_schedule.hpp (kMiniCudaServePieces).
- **Tier and regime:** EXACT (FAST / TURBO resolve the same CUDA prefill arithmetic); RTX PRO server, prompts 1..8209 rows, context 34816, 8 slots.
- **Exactness evidence:** EXACT: the served ids do not depend on the chunk, the pieces, the prompt share or the cohort. RTX receipts: q37 (12 prompt lengths 1..8208 rows x 5 arms: incumbent 128-row calls, whole 8192, 2048-row calls, 128-row pieces beside a decoding lane, staggered; logits and KV digests equal; lanes == lone at widths 2, 3, 4, 8, 9, 16, 17), q40 (a decoder built at 8192 rows == one built at 128 rows at 12 lengths, KV included), q41 (served C8 ids == C1 ids, 3 reps, EXACT and FAST), q42 (share 0 server ids == q41, C8 == C1 x3), q43 (== q42). Host: cohort_decode tests (the step trace and the share change no id).
- **Off switch:** --prefill-rows 128 (the incumbent chunk); STRIX_SERVE_PROMPT_SHARE=X replaces the pieces' prompt share (1 = the incumbent decode-owed schedule).
- **Measured gain:** RTX PRO 6000 server (context 34816, 8 slots, EXACT): decode gap while an 8K prompt is admitted beside a decoding lane 857-863 ms (whole calls, aa53a1a07, q35 arm) -> 197.4 / 196.2 ms (q42) and 190.4 / 189.9 ms (q43); the 8K prompt beside the lane 1,537 / 1,592 ms (q42) and 1,526 / 1,575 ms (q43), against 2,546 / 2,747 ms with prompt share 1 (q42 attribution arm, q41: 2.50 / 2.71 s) and 9.7 s with 128-row pieces (q35); 8K prefill alone 9,711 / 9,250 tok/s (q42) against 9,642 tok/s at the incumbent 128-row chunk build (q27); C8 aggregate 207.0 / 212.2 / 212.6 tok/s over 3 reps (q42). Attribution (ticket q42): STRIX_SERVE_STEP_TRACE=1 + a per-step trace sum; share 1 arm: STRIX_SERVE_PROMPT_SHARE=1.
- **Preconditions:** CUDA held-back served route; no bit-changing prefill row bound (W4A4, calibrated, narrow experts: the decoder states no piece rule); HIP keeps one candidate.

| Model | Binding |
| --- | --- |
| Qwen3.8 Flash-Next MoE | not bound: its server does not run the shared cohort scheduler (serve::FixedKvCohort / serve/cohort_decode); binding needs its backend to state a PromptPieceRule (piece rows whose bits do not depend on the cut) and a chunk-invariant prefill for the ladder |
| Qwen3.8 27B dense | not bound: the CUDA cohort bench (apps/cuda_qwen35_cohort_main.cu) runs the shared cohort scheduler without a piece rule (one prompt call); needs its prefill rows stated row-count invariant to bind |
| DeepSeek V4.1 Flash | not bound: its server does not run the shared cohort scheduler (serve::FixedKvCohort / serve/cohort_decode); binding needs its backend to state a PromptPieceRule (piece rows whose bits do not depend on the cut) and a chunk-invariant prefill for the ladder (two-rank server with its own prefill row resolution) |
| GLM 5.3 Flash | not bound: its server does not run the shared cohort scheduler (serve::FixedKvCohort / serve/cohort_decode); binding needs its backend to state a PromptPieceRule (piece rows whose bits do not depend on the cut) and a chunk-invariant prefill for the ladder |
| MiniMax M3.1 Flash | not bound: its server does not run the shared cohort scheduler (serve::FixedKvCohort / serve/cohort_decode); binding needs its backend to state a PromptPieceRule (piece rows whose bits do not depend on the cut) and a chunk-invariant prefill for the ladder |
| Inkling 2 Mini | bound: CUDA held-back served route (ladder 8192 -> 2048 -> 128, shared long pieces of 1024 rows beside a decoding lane); HIP: one candidate (its prefill is not chunk-invariant), pieces only on the served route lever (wave rows) |
| Hy4 Flash | not bound: its server does not run the shared cohort scheduler (serve::FixedKvCohort / serve/cohort_decode); binding needs its backend to state a PromptPieceRule (piece rows whose bits do not depend on the cut) and a chunk-invariant prefill for the ladder (rank server) |
| Gemma 4 / Nemotron E4B | not bound: its server does not run the shared cohort scheduler (serve::FixedKvCohort / serve/cohort_decode); binding needs its backend to state a PromptPieceRule (piece rows whose bits do not depend on the cut) and a chunk-invariant prefill for the ladder |

<a id="inkling2-served-packed-decode"></a>

## Inkling 2 Mini CUDA served decode: packed lone-lane MoE form

**Engine:** `inkling2-mini` (CUDA server). **Control:** --packed-decode / --expert-batch-decode (CLI and CUDA server). **Default:** ON (CUDA, every tier): every decode row on the packed one-row body; a cohort pass runs its rows in microscaled_r1::launch_rows (<= 16 rows per launch, each row the bits of a one-row launch).

The CUDA server builds its decoder with the command line's decode form: every decode row runs the packed one-row MoE body, a cohort pass in one rows launch per 16 rows, so every lane's bits equal its lone run at any cohort width. The grouped tile stays as the explicit --expert-batch-decode switch, in no tier's defaults. The served ids change against main's grouped server. CLI == server ids stay open: the server serves the held-back route (the last prompt token decoded as the first decode row), the CLI emits the first id from its prefill chunk.

- **Shared home:** include/strix/serve/decode_form.hpp (serve::resolve_decode_form); src/moe_core/microscaled_r1.hpp (packed one-row body, launch_rows).
- **Tier and regime:** EXACT reference (the CLI's EXACT decode form; the served ids change from main's grouped bits); RTX PRO server, 8 slots, C1 and C8.
- **Exactness evidence:** EXACT reference = the CLI's packed decode form. The served EXACT ids CHANGE against main's grouped server (q20 / q35: DIFFER); every lane equals its lone run at any width (q39 / q41 / q42: C8 lanes == C1 8/8, FAST == EXACT; CUDA fixture run_r1_rows: every launch_rows row == a one-row launch). CLI == server (fixed defect): the CUDA server runs the command line's route by default (served route row kMiniServedCliRoute, builtin 1; STRIX_INK_SERVED_CLI_ROUTE=0 = the former held-back route, where the last prompt token was the first decode row: q43 1/8 ids equal to the CLI). It prefills every prompt row on the CLI's calls and emits the first id from the final prefill row: q45 8/8 server ids == CLI ids (same rendering, reasoning_effort none) at the held-back route's speed (C1 102.1 vs 103.0 tok/s, C8 209.5-215.1 vs 213.0-213.3, gap 177-180 vs 177-179 ms, slot bytes equal); q44 fixture: served prefill == CLI prefill bitwise (first id, scores, KV, histories, 4 decode steps; pieces included). The served EXACT ids change from the held-back route's to the CLI's. A HIP server runs the route only with STRIX_INK_SERVED_CLI_ROUTE=1. Main's grouped server was not CLI == server either (q20). HIP (gfx1151, C8, 8 prompts x 256 tokens, EXACT): the default served route's ids equal the command line route's (receipts S9 == EB8 == EB8z, 8/8); main's held-back cohort route with grouped decode (EA8) differs in 7 of 8 prompts, so the HIP served EXACT ids also change, to the CLI's.
- **Off switch:** --expert-batch-decode.
- **Measured gain:** RTX PRO 6000 server (context 34816, 8 slots, EXACT): C1 decode 66.5 tok/s (main's grouped served form, q36) -> 100.2 tok/s (q42) / 100.7 tok/s (q43); C8 aggregate 166.8 tok/s (aa53a1a07, q27) -> 207.0 / 212.2 / 212.6 tok/s (q42, 3 reps). Ticket q42.
- **Preconditions:** CUDA server; HIP server: only through the served route lever row (refuses the flags).

| Model | Binding |
| --- | --- |
| Qwen3.8 Flash-Next MoE | not bound: its MoE decode runs its own form and switch (own catalog rows), not serve::resolve_decode_form |
| Qwen3.8 27B dense | not applicable: no routed experts |
| DeepSeek V4.1 Flash | not bound: its MoE decode runs its own form and switch (own catalog rows), not serve::resolve_decode_form |
| GLM 5.3 Flash | not bound: its MoE decode runs its own form and switch (own catalog rows), not serve::resolve_decode_form |
| MiniMax M3.1 Flash | not bound: its MoE decode runs its own form and switch (own catalog rows), not serve::resolve_decode_form (Packed MoE decode, STRIX_PF_P1 bit 0) |
| Inkling 2 Mini | bound: CLI (both backends) and CUDA server (every width); HIP server: through the served route lever row |
| Hy4 Flash | not bound: its MoE decode runs its own form and switch (own catalog rows), not serve::resolve_decode_form |
| Gemma 4 / Nemotron E4B | not applicable: no routed experts |

<a id="inkling2-screened-head"></a>

## Inkling 2 Mini CUDA EXACT screened greedy head

**Engine:** `inkling2-mini` (CUDA). **Control:** STRIX_INK_SCREENED_HEAD=0/1 (row inkling2-mini-screened-head@1). **Default:** ON in every tier (CUDA); HIP: its own binding.

A greedy pick whose scores nobody reads runs the shared EXACT screened head: same token and status as the full head, without materialising the full score row.

- **Shared home:** src/core/screened_head.hpp + src/core/screened_head_plan.hpp (EXACT screened greedy head).
- **Tier and regime:** EXACT, FAST, QUALITY, TURBO (inherits FAST); CUDA CLI and server decode, greedy picks without a score read.
- **Exactness evidence:** EXACT: bitwise the incumbent route. RTX receipts: q16 on the #1280 head (9/9 logits, 13/13 ids, CLI and served), q26 CLI and q27 served (ids equal row off vs on), q38 served held-back fixture with the rows on (every arm equal at 34 / 130 / 8209 prompt rows, digests equal to the rows off).
- **Off switch:** STRIX_INK_SCREENED_HEAD=0 (the full head).
- **Measured gain:** Both rows together, RTX PRO server (ticket q27, strix-serve of aa53a1a07, context 34816, 8 slots, EXACT without vs with the rows): 8K prefill 9,642 -> 10,998 tok/s (+14 %), C1 decode 72.6 -> 73.7 tok/s, C8 aggregate 166.8 -> 167.8 tok/s; not measured apart.
- **Preconditions:** CUDA greedy picks that return no score row; a step that returns or reads scores keeps the full head.

| Model | Binding |
| --- | --- |
| Qwen3.8 Flash-Next MoE | not bound: candidate (decode); the shared head exists, the engine's greedy pick does not call it (lev_x T18) |
| Qwen3.8 27B dense | not bound: candidate (decode); the shared head exists, the engine's greedy pick does not call it (lev_x T18) |
| DeepSeek V4.1 Flash | not bound: candidate (decode); the shared head exists, the engine's greedy pick does not call it (lev_x T18) |
| GLM 5.3 Flash | not bound: candidate (decode); the shared head exists, the engine's greedy pick does not call it (lev_x T18) |
| MiniMax M3.1 Flash | not bound: candidate (decode); the shared head exists, the engine's greedy pick does not call it (lev_x T18) |
| Inkling 2 Mini | bound: CUDA (this row: default in every tier, CLI and server) and HIP (its own binding, STRIX_SCREENED_HEAD) |
| Hy4 Flash | not bound: candidate (decode); the shared head exists, the engine's greedy pick does not call it (lev_x T18) |
| Gemma 4 / Nemotron E4B | not bound: candidate (decode); the shared head exists, the engine's greedy pick does not call it (lev_x T18) |

<a id="inkling2-cuda-flash-bias-ahead"></a>

## Inkling 2 Mini CUDA sliding attention bias look-ahead

The prepared CUDA flash path loads the next key tile's relative bias while computing the current tile.
It defaults on for causal sliding windows of at least 256 keys within the bias table extent.
Full-prefix, shorter-window, bidirectional and bias-free forms keep their existing schedules.
`STRIX_CUDA_FLASH_BIAS_AHEAD=0` restores the previous schedule on eligible shapes after restart.

The look-ahead uses the same bias addresses, masking and FP32 score arithmetic. The RTX PRO
prepared-step fixture and resident Inkling logits, KV and history digests matched bitwise.
The repeated 1,024-key sliding fixture measured approximately 57.4 to 41.0 microseconds per launch.
Current resident and served wall timing remain pending.

<a id="inkling2-attn-projected-bias"></a>

## Inkling 2 Mini CUDA EXACT projected relative bias in the prompt flash

**Engine:** `inkling2-mini` (CUDA). **Control:** STRIX_INK_ATTN_PROJECTED_BIAS=0/1 (row inkling2-mini-attn-projected-bias@1). **Default:** ON in every tier (CUDA); HIP: its own projected route.

The CUDA prompt flash projects the relative attention bias itself (cuda_core::PreparedBf16Projection) instead of reading the bias image; same bits.

- **Shared home:** src/attn_core/dense_flash_prefill.hpp (projected bias) + cuda_core::PreparedBf16Projection.
- **Tier and regime:** EXACT, FAST, QUALITY, TURBO (inherits FAST); CUDA prefill (CLI and served prompts).
- **Exactness evidence:** EXACT: bitwise the incumbent route. RTX receipts: q16 on the #1280 head (9/9 logits, 13/13 ids, CLI and served), q26 CLI and q27 served (ids equal row off vs on), q38 served held-back fixture with the rows on (every arm equal at 34 / 130 / 8209 prompt rows, digests equal to the rows off).
- **Off switch:** STRIX_INK_ATTN_PROJECTED_BIAS=0 (the image route).
- **Measured gain:** Both rows together, RTX PRO server (ticket q27, strix-serve of aa53a1a07, context 34816, 8 slots, EXACT without vs with the rows): 8K prefill 9,642 -> 10,998 tok/s (+14 %), C1 decode 72.6 -> 73.7 tok/s, C8 aggregate 166.8 -> 167.8 tok/s; not measured apart.
- **Preconditions:** CUDA prompt flash of more than one row (a one-row call keeps the image route).

| Model | Binding |
| --- | --- |
| Qwen3.8 Flash-Next MoE | not applicable: its attention has no relative-bias term to project |
| Qwen3.8 27B dense | not applicable: its attention has no relative-bias term to project |
| DeepSeek V4.1 Flash | not applicable: its attention has no relative-bias term to project |
| GLM 5.3 Flash | not applicable: its attention has no relative-bias term to project |
| MiniMax M3.1 Flash | not applicable: its attention has no relative-bias term to project |
| Inkling 2 Mini | bound: CUDA prompt flash (this row: default in every tier); HIP selects its projected route in its own binding |
| Hy4 Flash | not applicable: its attention has no relative-bias term to project |
| Gemma 4 / Nemotron E4B | not applicable: its attention has no relative-bias term to project |

<a id="prompt-band-edge-timing"></a>

### Shared prompt band edge timing

**Engine:** shared (`include/strix/engine_profile.hpp`: `BandEvidence`, `ladder_min_context`). **Control:** data in each
band row: `lower_edge_unproven` marks a lower edge with no timing within 3 tokens; `narrow_to_floor` (true in the Qwen3.8 27B 1-2,048 and DeepSeek R512 rows)
starts such a band at its first winning in-band timing. **Default:** every other band row keeps its nominal band; the
27B first window band starts at 64 tokens (timed ties at 4 and 16 tokens, wins from 64) and the DeepSeek R512 band starts at 8,128. **Inventory:** `strix-band-inventory json|markdown` generates [band-edges.json](band-edges.json) and
[band-edges.md](band-edges.md); the `strix-band-inventory-current` test keeps them current and reports pending edges
without failing. **Device plan:** `bash scripts/bench/bench.sh campaign band-edges plan` (ABBA timings at the lower,
middle and upper edge of each band); a row's edge is set from those timings, never before.

One band row has an untimed lower edge: DeepSeek V4.1 Flash pair FAST decoder replay R=512 4,096-8,192 (timed 8,128 / 8,192; effective band starts at 8,128). Timed lower edges (timed points in brackets): DeepSeek V4.1 Flash pair D1
prefill 4,096-8,192 (4,096, 8,128, 8,192) and 8,193-32,768 (8,193, 32,768), D1 alone against EXACT x1.19-1.30 / x1.21
at 4,096 / 8,193 (quality runner), nominal edges kept; GLM-5.3 Flash pair FAST WMMA prefill bundle
2,049-8,192 (2,049, 4,096, 8,192): x1.37 / x1.47 at 2,049 / 4,096, edge kept and the row states the lower ratio x1.37;
Qwen3.8 Flash Next TURBO cap9 4,096-8,192 (timed 4,096, 8,192) and 8,193-32,768 (8,193, 32,768);
Qwen3.8 27B 512-row window 2,049-8,192 (2,049, 4,096, 8,192) and 8,193-24,576 (8,193, 24,576); the 27B 1-2,048 row is
narrowed to 64-2,048 (timed 64, 256, 1,024, 2,048). Inkling 2 Mini TURBO IU4 (4,307-8,236 and 8,237-32,760) is timed
at both edges. The GLM TURBO row at 31,258 tokens is a
fixed key, not a band.

| Model | Band edge state |
|---|---|
| DeepSeek V4.1 Flash | 4 pair rows timed at both edges |
| GLM-5.3 Flash | pair FAST row timed at both edges (x1.37 at 2,049) |
| Qwen3.8 Flash Next | timed at both edges |
| Qwen3.8 27B | 2 rows timed at both edges, 1 row narrowed to its floor (64) |
| Inkling 2 Mini | timed at both edges |
| MiniMax M3.1 Flash, Hy4 Flash, Nemotron 3.5 Bolt E4B | no band-bound timing rows |

<a id="strixpack-grouped-experts"></a>
## Strix pack for grouped experts

**Control** `strix-lowbit-calib-pack --storage SUBSTRING=sp2|sp3|sp4` or `--plan FILE`.
**Default** Explicit host option. **Shared home** `src/weight/lowbit_pack.cpp`, `src/weight/pack_plan.cpp`
and `src/moe_core/grouped_strixpack.hpp`. The host reference projects mixed-width expert rows
against the shared expert-major plan. SP2, SP3 and SP4 use 36, 52 and 68 bytes per 128 weights.
A plan can promote higher-use experts to SP3 under a declared memory budget.
Synthetic fixtures compare packed bytes and FP32 reference arithmetic. Model quality and device timing are pending.

<a id="strixpack-host-simd"></a>
## Strix Pack host SIMD

**Shared home** `src/core/strixpack_cpu.cpp` and `src/core/strixpack_cpu_x86.hpp`.
**Control** Automatic AVX2/FMA or AVX-512 dispatch when processor and OS state support it.
Callers can choose `CpuIsa::scalar` for comparison. The grouped reference uses the shared fused
projection. Its SIMD lanes hold independent weight rows and apply a fused multiply-add in ascending K.
The [conformance suite](engine/strix-pack-v1.md#exactness-classes) compares the decode and projection bits
to the scalar oracle and the common fixtures. This is pack-level exactness on the host reference route.

Single-thread Release measurement on Core i7-13700K, Windows Balanced power plan, 4096×4096 packed
rows, one activation vector for projection. Each result is the median of three runs, each with
seven interleaved timed passes per ISA after warm-up. The numerator is packed bytes read, including
the group scales. Decode writes FP32 weights. Projection writes one FP32 result per row.

| Format | Decode scalar to AVX2 (MB/s) | Decode gain | Fused scalar to AVX2 (MB/s) | Fused gain |
|---|---:|---:|---:|---:|
| SP4 | 371 to 671 | 1.81× | 159 to 925 | 5.83× |
| SP3 | 155 to 513 | 3.31× | 72 to 365 | 5.06× |
| SP2 | 191 to 392 | 2.05× | 95 to 621 | 6.54× |

MB/s uses decimal units. AVX-512 compiled in the same build and requires an AVX-512 host for execution.

| Model | Production engine binding |
|---|---|
| inkling2-mini | Host reference only |
| qwen3.8-flash-next | Host reference only |
| qwen3.8-27b | Host reference only |
| deepseek-v4.1-flash | Host reference only |
| glm-5.3-flash | Host reference only |
| minimax-m3.1-flash | Host reference only |
| hy4-flash | Host reference only |
| nemotron-3.5-bolt-e4b | Host reference only |

<a id="strixpack-layer-moments"></a>
## Layer-streamed calibration moments

**Control** `MomentSet::flush_layer`, optional `MomentLayout::diagonal`, repeated `--moments` and
`--moments-bytes`. **Default** Explicit host option. **Shared home** `include/strix/weight/calib_moments.hpp`.
Diagonal capture uses K FP64 values per input and the largest active input's K values as update scratch.
The layer writer retains window provenance and releases completed arrays. Diagonal clipping is an approximation
to the full covariance proxy. The host tests check the memory limit and file round trips.

<a id="strixpack-sharded-sources"></a>
## Sharded Strix pack sources

**Control** `strix-lowbit-calib-pack --model INDEX_OR_DIRECTORY`. **Default** Explicit host option.
**Shared home** `src/weight/pack_source.cpp`. One matrix and its original scale bytes feed the FP32 coder
through the shared BF16, MXFP4 or FP8 block decoder. The streaming writer retains entry metadata while
writing payloads. Host tests check arithmetic and reject inconsistent shard mappings.

| Model | Sharded pack input | Layer moments | Grouped Strix pack |
|---|---|---|---|
| qwen3.8-flash-next | Offline safetensors interface | Capture binding pending | Device binding pending |
| qwen3.8-27b | Offline safetensors interface | Capture binding pending | Dense model |
| deepseek-v4.1-flash | Offline safetensors interface | Capture binding pending | Device binding pending |
| glm-5.3-flash | Offline safetensors interface | Capture binding pending | Device binding pending |
| minimax-m3.1-flash | Offline safetensors interface | Capture binding pending | Device binding pending |
| hy4-flash | Offline safetensors interface | Capture binding pending | Device binding pending |
| nemotron-3.5-bolt-e4b | Offline safetensors interface | Capture binding pending | Device binding pending |
| inkling2-mini | Offline safetensors interface | Existing full capture, layer binding pending | Device binding pending |

The offline source contract applies to matrices in the supported encodings and ranks. ERNIE has a
sizing example and needs a model binding. See [calibrated low-bit packs](engine/lowbit-calibration.md#host-strix-packs-for-grouped-experts).

<a id="strixpack-host-role-study"></a>
## CPU Strix pack role study

`--pack-study` is an explicit CPU option to capture diagonal moments and routes and isolate compact
projections on held-out text. The shared Strix pack reference decodes each group scale once and uses
the existing ascending-column FMA chain. A model description carries formats and coder choices.
Logical weight bytes per B1 decode step are computed from the checkpoint and model schedule.

| Model | CPU role study binding |
|---|---|
| qwen3.8-flash-next | Pending |
| qwen3.8-27b | Pending |
| deepseek-v4.1-flash | Pending |
| glm-5.3-flash | Pending |
| minimax-m3.1-flash | Pending |
| hy4-flash | Pending |
| nemotron-3.5-bolt-e4b | Pending |
| inkling2-mini | Text CPU reference with BF16, NVFP4 and MXFP8 sources |

### Hy4 Flash measured pair placement and verification costs

Hy4’s shared placement policy can select whole-model TP for FAST and TURBO pair
decode when a deployment installs a winning identity receipt. The receipt matches the
declared pair, measured USB4 channel, layout, prompt, context and decode-length bands. It must show
a gain over the layer split and over one node beyond measured noise. Without a
matching receipt, the pair uses the layer split. Prefill-only commands and the EXACT
tier keep their existing layer placement. The TP path prefills each rank independently.

Set `STRIX_PLACEMENT_RECEIPT` or pass `--pair-receipt FILE` on each rank. Use the same
topology declaration and receipt on both nodes. The rank prints the execution fields
even while commissioning a pair. This schema records the measured comparison:

```toml
schema = "strix-placement-receipt/v1"
id = "deployment-measurement-id"
verdict = "identity"
model = "hy4-flash"
lever = "hy4_tp_mtp_decode"
pair = "<execution.pair>"
link = "<execution.link>"
layout = "<execution.layout>"
device = "<execution.device>"
min_context = 2048
max_context = 2048
min_prompt_rows = 277
max_prompt_rows = 277
min_decode_tokens = 300
max_decode_tokens = 300
speedup = 1.0
single_speedup = 1.0
noise = 0.02
```

Replace the example bands and ratios with measured values. Ratios of 1.0 keep the
layer route. Use `--placement layers` with `strix run --device-count 2` to pin it.
`--verify-ms` accepts an explicit eight-value R1–R8 cost table on the native MTP rank
entry point. It changes the draft width selected by the arbiter. The target verifies
every candidate and emits its own greedy IDs. The default retains the plain-step cost
model pending a matched timing comparison.

| Model | Receipt-bound TP placement | Explicit verify cost table |
| --- | --- | --- |
| DeepSeek V4.1 Flash | Unbound | Unbound |
| Qwen3.8 Flash Next | Unbound | Unbound |
| Qwen3.8-27B | Unbound | Unbound |
| Inkling 2 Mini | Unbound | Unbound |
| GLM-5.3 Flash | Unbound | Unbound |
| MiniMax M3.1 Flash | Unbound | Unbound |
| Nemotron 3.5 Bolt E4B | Unbound | Unbound |
| Hy4 Flash | FAST/TURBO with a matching receipt | Explicit MTP rank option |

<a id="spec-arbiter-probe-episodes"></a>

## Shared speculation arbiter: measured probe episodes

**Engine:** `shared`. **Control:** `STRIX_SPEC_PROBE_LOSS` (a value in [0, 1); 0 = the previous fixed re-probe interval, bit-identical), one resolver for command line and server (`spec::resolve_probe_loss`). **Default:** per model and backend as data in the model TOML (`[drafter.policy.probe_loss]`): 0.015 only for Inkling 2 Mini CUDA (`models/inkling2-mini.toml`, receipt below); every other engine keeps the fixed interval until its off-vs-on device arms exist.

A probe of a learned per-depth drafter runs the deepest legal window and opens an episode whose realized ledger (every model pass at the plain row's ms per token; allowance half a priced excess, credit capped at three probe walls) keeps the drafter while it is not losing; the closed episode's realized loss paces the next probe. Bound: exploration loses at most probe_loss of decode time plus one episode and the first measurements.

- **Shared home:** include/strix/spec/selector/drafting.hpp + src/spec/selector/drafting.cpp (spec::Arbiter); include/strix/spec/selector/probe_policy.hpp (resolver, switch); the per-model value is `[drafter.policy.probe_loss]` in the model TOML.
- **Tier and regime:** EXACT, FAST, QUALITY, TURBO; speculative decode at one request.
- **Exactness evidence:** Drafts never change emitted tokens (greedy verify). RTX q47: ids equal on code and prose (new auto == off == q46 resident).
- **Off switch:** `STRIX_SPEC_PROBE_LOSS=0`.
- **Measured gain:** RTX PRO, ticket q48, Inkling 2 Mini CUDA CLI EXACT 256 tokens: code 130.2 / 131.4 tok/s vs off 90.8 and the previous default 116.0 (51 of 54 passes drafted); prose 91.3 / 91.2 vs off 94.8 (0.963x: the bound at one 255-token request is 0.96x = probe_loss 1.5 % + the opening measurements ~2 % of a 2.7 s decode). q47 (the previous charged probe): code 88.4 (6 of 250 passes drafted). Host closed-loop trace, 64 requests: code 1.21x plain (always drafting 1.32x), prose 0.970x.
- **Preconditions:** Learned walls (not frozen prices), a per-depth drafter (model_draft_ms), charge_probe on.

| Model | Binding |
| --- | --- |
| Qwen3.8 Flash-Next MoE | fixed re-probe interval by default (no device receipt); STRIX_SPEC_PROBE_LOSS=0.015 runs the episodes in the Qwen spec CLIs (apps/*qwen35_spec_main, learned MTP chain through spec::BlockDrafter) |
| Qwen3.8 27B dense | fixed re-probe interval by default (no device receipt); STRIX_SPEC_PROBE_LOSS=0.015 runs the episodes in the Qwen spec CLIs (apps/*qwen35_spec_main, learned MTP chain through spec::BlockDrafter) |
| DeepSeek V4.1 Flash | not affected: the DSpark batch drafter is a black-box measured pass (model_pass_ms), a different arbiter branch |
| GLM 5.3 Flash | not affected: the MTP pair arbiter prices a black-box pass / frozen prices, a different arbiter branch |
| MiniMax M3.1 Flash | not applicable: no drafter |
| Inkling 2 Mini | default on in the CUDA serial CLI (receipt above); HIP and CPU serial CLI keep the fixed interval until their device arms exist; the server's cohort context drafter is lookup (unchanged) |
| Hy4 Flash | fixed re-probe interval by default (no device receipt); STRIX_SPEC_PROBE_LOSS=0.015 runs the episodes in the Hy4 rows (learned chain through spec::BlockDrafter) |
| Nemotron 3.5 Bolt E4B | not applicable: no drafter |

<a id="inkling2-drafting-step-graph"></a>

## Inkling 2 Mini CUDA drafting runs keep the one-row step graph

**Engine:** `inkling2-mini`. **Control:** the step graph route. **Default:** on.

A drafting run's plain passes replay the captured one-row step: the drafter tap is written at the step descriptor's device row, so an eager verify append no longer invalidates the graph.

- **Shared home:** src/core/row_transforms.hpp (StoreBf16SliceAtRow); src/inkling2 binding.
- **Tier and regime:** EXACT, FAST, QUALITY, TURBO; CUDA CLI speculative decode.
- **Exactness evidence:** EXACT: the graph replays the same eager kernels; the drafter tap is stored at the step descriptor's row (StoreBf16SliceAtRow). RTX q47: ids equal to the resident non-speculative run (code) and to off (prose).
- **Off switch:** --no-step-graph (eager).
- **Measured gain:** RTX PRO, tickets q47 vs q46 (CLI EXACT 256 tokens): the plain row in a drafting run 22.4 -> 11.0 ms; prose auto 57.2 -> 91.7 tok/s (off 94.6).
- **Preconditions:** CUDA resident decoder with DSpark/MTP taps; plain (serial) passes of a drafting run.

| Model | Binding |
| --- | --- |
| Qwen3.8 Flash-Next MoE | not bound: the shared row store exists; the engine has no captured step with drafter taps |
| Qwen3.8 27B dense | not bound: the shared row store exists; the engine has no captured step with drafter taps |
| DeepSeek V4.1 Flash | not bound: the shared row store exists; the engine has no captured step with drafter taps |
| GLM 5.3 Flash | not bound: the shared row store exists; the engine has no captured step with drafter taps |
| MiniMax M3.1 Flash | not bound: the shared row store exists; the engine has no captured step with drafter taps |
| Inkling 2 Mini | bound: CUDA CLI (this row) |
| Hy4 Flash | not bound: the shared row store exists; the engine has no captured step with drafter taps |
| Nemotron 3.5 Bolt E4B | not bound: the shared row store exists; the engine has no captured step with drafter taps |

<a id="inkling2-verify-lanes-screened-head"></a>

## Inkling 2 Mini CUDA verify windows and cohort passes pick through the lanes screened head

**Engine:** `inkling2-mini`. **Control:** STRIX_INK_SCREENED_HEAD=0/1. **Default:** ON in every tier (CUDA).

A greedy verify window of up to 8 rows picks every row through the lanes form of the shared EXACT screened head instead of the full BF16 head per row. A served cohort pass (one decode row per slot) picks every lane the same way when the screened-head lever built its plane and no lane reads its scores: the plane is read once for the cohort instead of the full BF16 head once per lane.

- **Shared home:** src/cuda/core/head_screened.cuh (lanes); src/core/resident_greedy.hpp (enqueue_produced_rows).
- **Tier and regime:** EXACT, FAST, QUALITY, TURBO; CUDA CLI speculative verify.
- **Exactness evidence:** EXACT: lane l is bitwise the R=1 screened head (device test cuda_core_screened_head_test, lanes 1-32: 0 lanes differ); RTX q47 ids equal. Cohort passes: lane l is the one-row screened head of its row (the pass-2 body is the incumbent R=1 body, the pick rule is a total order, the bound is rigorous with a fall back to all rows), so ids are the incumbent ids by construction; score rows stay deferred and a read projects them with the same `project_head` over the same hidden rows, so logits read are equal too. RTX ch1 (11-27, build 87b9b21e9e, 8 served requests): ids EQUAL 46 / DIFF 0 vs the full head.
- **Off switch:** STRIX_INK_SCREENED_HEAD=0.
- **Measured gain:** Device bench at the Inkling head shape (q47): 8 lanes 696.8 -> 430.6 us per verify head (full head per row vs lanes screened); decode tok/s not measured apart. Cohort: ch1 (11-27, build 87b9b21e9e, 8 requests) 214 -> 241 tok/s aggregate, one run, not an A/B campaign figure.
- **Preconditions:** CUDA greedy verify windows of <= 8 rows without a score read; cohort passes when the screened-head lever built its plane, no lane reads its scores, lanes <= `max_lanes` and the head is BF16 (a compact head keeps its own pick).

| Model | Binding |
| --- | --- |
| Qwen3.8 Flash-Next MoE | not bound: candidate (speculative verify); the lanes head exists, the engine's verify pick does not call it |
| Qwen3.8 27B dense | not bound: candidate (speculative verify); the lanes head exists, the engine's verify pick does not call it |
| DeepSeek V4.1 Flash | not bound: candidate (speculative verify); the lanes head exists, the engine's verify pick does not call it |
| GLM 5.3 Flash | not bound: candidate (speculative verify); the lanes head exists, the engine's verify pick does not call it |
| MiniMax M3.1 Flash | not bound: candidate (speculative verify); the lanes head exists, the engine's verify pick does not call it |
| Inkling 2 Mini | bound: CUDA verify windows and served cohort passes (this row) |
| Hy4 Flash | not bound: candidate (speculative verify); the lanes head exists, the engine's verify pick does not call it |
| Nemotron 3.5 Bolt E4B | not bound: candidate (speculative verify); the lanes head exists, the engine's verify pick does not call it |
<a id="gfx1151-lowbit-rows"></a>

## gfx1151 resident low-bit group-scale tiles

Select the `strix-halo-128` device profile on gfx1151 to use the measured `lowbit_rows = { small_rows = 64, wide_panels = 64 }`.
The HIP gate binds the schedule and the shared projection core uses it for standalone and grouped q4_g64 / q6_g64
FP16 group-scale launches. Rows 1–64 use small-M. Within that range, 17–32 rows use a 32-row block when the launch
has at least 64 panels. Rows above 64 use the 128-row tile. Explicit `lowbit_rows` values in the device entry override
the profile. Omit both sources to use the 128-row tile throughout. The FP32 sweep and the scale-folded candidate keep their
existing arithmetic and schedule with catalogue data.

- **Host identity:** The modeled 16-row and 128-row schedules match the CPU group-scale reference bit for bit for
  both storages at M = 1, 8, 64, 65 and 128. The host tests also cover the wide-block predicate and standalone sweep cells.
- **Status:** identity + timing PASS on gfx1151 (low-bit bench rows 1..129 equal to the host reference; Inkling 2 Mini TURBO q4 explicit arm: 16 decode logits rows and ids equal; B=1, 127 steps: 41.36 -> 27.92 ms/step, 24.2 -> 35.8 tok/s, ids equal). The device-profile option has no tier decision row.

| Model | gfx1151 impact | Device evidence |
|---|---|---|
| inkling2-mini | HIP resident low-bit decode head and attention projections, CLI and serving | identity + timing PASS (B=1 41.36 -> 27.92 ms/step, ids equal) |
| qwen3.8-flash-next | no resident q4_g64 / q6_g64 FP16 binding | outside ticket |
| qwen3.8-27b | no resident q4_g64 / q6_g64 FP16 binding | outside ticket |
| deepseek-v4.1-flash | no resident q4_g64 / q6_g64 FP16 binding | outside ticket |
| glm-5.3-flash | no resident q4_g64 / q6_g64 FP16 binding | outside ticket |
| minimax-m3.1-flash | no resident q4_g64 / q6_g64 FP16 binding | outside ticket |
| hy4-flash | no resident q4_g64 / q6_g64 FP16 binding | outside ticket |
| nemotron-3.5-bolt-e4b | no resident q4_g64 / q6_g64 FP16 binding | outside ticket |

<a id="cuda-one-row-latency-forms"></a>

## CUDA one-row latency forms: tiled residual bank readout and narrow rounded output split

**Engine:** `shared`. **Control:** none (selected by rows == 1 and the form's own admission). **Default:** on (CUDA).

One-row callers of the residual bank readout and of a one-projection rounded narrow dense row take the latency forms the decode program route already bound; one launch replaces one launch, so captured steps keep their node count.

- **Shared home:** src/core/residual_mix.hpp, src/core/dense_bf16_narrow_plan.hpp; src/cuda/core/mix_cuda.cuh, src/cuda/core/mix_cuda_latency.cuh, src/cuda/core/dense/bf16_rows.hpp
- **Tier and regime:** EXACT, FAST, QUALITY, TURBO; CUDA one-row decode
- **Exactness evidence:** EXACT: tests/cuda_core/mixlat_cuda_fixture.cu: bank tiled bitwise vs K8c and the resident CUDA readout; output split bitwise vs group_round (4608x64, 32x16, 160x48). RTX q52c / q54 (builds carrying both forms on the resident route): ids equal to the q46 resident run (code) and to q47 off (prose).
- **Off switch:** none needed: bitwise the incumbent's result; the incumbent stays wherever the form does not admit the shape
- **Measured gain:** RTX PRO, Inkling 2 Mini CUDA step program r1: 102.8 -> 109.9 tok/s with both forms. Resident route: inside the q52c / q54 builds, not measured apart.
- **Preconditions:** CUDA; one row; residual readout inside latency_grid (width <= 4096); one rounded projection with <= 64 outputs and 16-byte aligned weights and input. Every other shape keeps the incumbent.

| Model | Binding |
| --- | --- |
| Qwen3.8 Flash-Next MoE | not bound: no CUDA one-row caller of launch_mix or of a one-projection rounded narrow dense row; binds automatically when one calls them |
| Qwen3.8 27B dense | not bound: no CUDA one-row caller of launch_mix or of a one-projection rounded narrow dense row; binds automatically when one calls them |
| DeepSeek V4.1 Flash | not bound: no CUDA one-row caller of launch_mix or of a one-projection rounded narrow dense row; binds automatically when one calls them |
| GLM 5.3 Flash | not bound: no CUDA one-row caller of launch_mix or of a one-projection rounded narrow dense row; binds automatically when one calls them |
| MiniMax M3.1 Flash | not bound: no CUDA one-row caller of launch_mix or of a one-projection rounded narrow dense row; binds automatically when one calls them |
| Inkling 2 Mini | bound: CUDA resident and step-program routes (controller bank readout, controller down projection) |
| Hy4 Flash | not bound: no CUDA one-row caller of launch_mix or of a one-projection rounded narrow dense row; binds automatically when one calls them |
| Nemotron 3.5 Bolt E4B | not bound: no CUDA one-row caller of launch_mix or of a one-projection rounded narrow dense row; binds automatically when one calls them |

<a id="verify-window-program"></a>

## Session row append: staged verify window programs

**Engine:** `shared`. **Control:** backend member try_window_graph(chunk, work, taped); Inkling 2 Mini: STRIX_INKLING_WINDOW_PROGRAMS=0 (off switch). **Default:** on for Inkling 2 Mini CUDA with the EXACT levers the fixture covers (every width captured at load when a drafter is loaded; prompts keep the window programs).

A taped staged verify window is offered to the backend after its eager checkpoints; a backend may replay one captured program per window rows, else the work runs eagerly. Inkling 2 Mini CUDA captures every width at load (a drafter loaded) and keeps the programs across prompts, so no capture wall enters a timed decode.

- **Shared home:** include/strix/session/kv_row_append.hpp, src/core/resident_greedy.hpp; src/inkling2 binding
- **Tier and regime:** EXACT, FAST, QUALITY, TURBO; CUDA CLI speculative decode (verify windows)
- **Exactness evidence:** EXACT verification: q52r device fixture (Inkling 2 Mini CUDA, programs vs eager windows) 42,525 items, 0 differing, programs ran at every width 2..8; q53: ids equal to the q46 resident run with the programs on; q64: ids equal to q46 R0 (code) and q47 Fp (prose) with the load-time capture. Host: tests/session_conv_tape_tests.cpp (offer after the checkpoints, accept == decline), strix-e2i-step-inputs-tests (window block valid mask).
- **Off switch:** STRIX_INKLING_WINDOW_PROGRAMS=0 runs every staged verify window eagerly; profiles the fixture does not cover decline with the reason
- **Measured gain:** q64 (RTX PRO, Inkling 2 Mini CUDA CLI EXACT 256 tokens, --speculation auto, the default: programs on, every width captured at load, prewarmed 7 == captured 7; ids equal in all 10 arms): code 176.51 / 176.99 tok/s warm and 174.82 / 176.82 / 176.17 cold vs 133.57 / 132.50 eager (+32.9 %, 51 model passes 201/342 in every arm); prose 99.51 vs 99.22 eager (programs not slower). Earlier q62 (widths captured inside the decode): code +28.4 %, prose 97.81 vs 99.41 (-1.6 %): that capture wall is what the load-time capture removed. The q53 / q60 collapses (4 / 6 model passes) were capture walls closing the arbiter's probe episode, fixed in the shared arbiter (cold passes out of the episode).
- **Preconditions:** a backend that defines try_window_graph; taped staged verify windows of 2..16 rows without score reads.

| Model | Binding |
| --- | --- |
| Qwen3.8 Flash-Next MoE | not bound: no backend defines try_window_graph; appends unchanged (eager) |
| Qwen3.8 27B dense | not bound: no backend defines try_window_graph; appends unchanged (eager) |
| DeepSeek V4.1 Flash | not bound: no backend defines try_window_graph; appends unchanged (eager) |
| GLM 5.3 Flash | not bound: no backend defines try_window_graph; appends unchanged (eager) |
| MiniMax M3.1 Flash | not bound: no backend defines try_window_graph; appends unchanged (eager) |
| Inkling 2 Mini | bound: CUDA resident decoder window programs, default on (EXACT levers; q52r identity, q62 timing) |
| Hy4 Flash | not bound: no backend defines try_window_graph; appends unchanged (eager) |
| Nemotron 3.5 Bolt E4B | not bound: no backend defines try_window_graph; appends unchanged (eager) |

<a id="inkling2-auto-hybrid-route"></a>

## Inkling 2 Mini CUDA auto speculation: hybrid route

**Engine:** `inkling2-mini`. **Control:** --speculation auto (CUDA CLI); STRIX_INKLING_PLAIN_ROW_ROUTE=resident. **Default:** on (CUDA CLI --speculation auto, BF16 weights, no FAST weight-image levers).

In a drafting run the speculator's one-row steps run on the CUDA step program over the resident decoder's own state (it stores the drafter taps); drafting passes stay on the resident verify windows.

- **Shared home:** src/exec/catalog_cuda_decode.{hpp,cu} (Bf16SliceAtRow); src/inkling2 binding
- **Tier and regime:** EXACT, FAST, QUALITY, TURBO; CUDA CLI speculative decode
- **Exactness evidence:** EXACT: both routes run the same arithmetic on the same decoder state; the step program stores the drafter taps through the shared Bf16SliceAtRow leaf. RTX q54: ids equal to the q46 resident run (code) and to q47 off (prose); acceptance 201/343 unchanged.
- **Off switch:** STRIX_INKLING_PLAIN_ROW_ROUTE=resident (every row on the resident decoder); --speculation off
- **Measured gain:** RTX PRO, ticket q54 (CLI EXACT 256 tokens): code 132.80 tok/s vs 97.23 on the plain step program (+36.6 %); prose 98.05 vs 101.49 on the plain step program (0.966x; q52c all-resident auto 91.66). Measured on one code and one prose prompt (256 tokens each), not a bound for other content: prose 0.966x the plain program (the arbiter's 8 probe passes), code +36.6 %. A run that cannot draft (token sampling, an embeddings prompt) runs every decode row on the step program; for a greedy embeddings prompt this path is new (the program route had no embeddings prefill) and has no device receipt. Without a model drafter (no drafter file, or --dspark off) auto still takes the verifying route and speculates from context only (lookup windows); not measured.
- **Preconditions:** CUDA build with the step program; BF16 weight storage; no route tap, no combine image, no prepared round fold, no narrow experts.

| Model | Binding |
| --- | --- |
| Qwen3.8 Flash-Next MoE | not bound: no CUDA step program with drafter taps next to a verifying route |
| Qwen3.8 27B dense | not bound: no CUDA step program with drafter taps next to a verifying route |
| DeepSeek V4.1 Flash | not bound: no CUDA step program with drafter taps next to a verifying route |
| GLM 5.3 Flash | not bound: no CUDA step program with drafter taps next to a verifying route |
| MiniMax M3.1 Flash | not bound: no CUDA step program with drafter taps next to a verifying route |
| Inkling 2 Mini | bound: CUDA CLI (this row) |
| Hy4 Flash | not bound: no CUDA step program with drafter taps next to a verifying route |
| Nemotron 3.5 Bolt E4B | not bound: no CUDA step program with drafter taps next to a verifying route |

<a id="speculation-probability-binary64-v1"></a>

### Sampled speculation probability identity binary64-v1

The shared sampled-cycle API accepts `SpeculationProbabilityIdentity::binary64_v1`
for supplied probability rows. It uses a binary64 compensated total in token ID
order, nearest-even division, the existing binary64 token decision and residual
sums in token order. Admission requires IEEE binary64 evaluation, nearest-even
rounding and gradual subnormals. The counter-key inputs and draws are the caller's.
The identity is opt-in. Calls with `SpeculationProbabilityIdentity::legacy` keep the
platform's long-double normalization and receipt arithmetic. The binary64 golden
covers a target bonus on a cumulative boundary, a halfway normalization and a
rejected proposal that consumes a residual draw. No latency measurement is available.

<a id="device-sampling-boundaries"></a>

### Device sampling-v1 boundaries

The device bit key ranks positive zero above negative zero. For an exact signed-zero
tie, the host transform picks the smaller token ID. With more than 2,048 kept
entries, the device's unfiltered inverse CDF compares a scaled draw against raw
weights in a fixed parallel order. The device's large top-p uses fixed-point
mass quantiles. The host sums normalized entries sequentially. These forms can
select adjacent tokens even when the exponential weights are exact. The shared
device test executable accepts `--boundary-audit-only` for signed zeros and
draws around 0.5 in both large-row forms.

Select `STRIX_SAMPLE_PATH=host` on the shared sampling-v1 route to use the host
transform for target and draft. The device draft vocabulary API accepts append-only
entry IDs. A different vocabulary with the same number of entries requires a new
sampler.
<a id="cuda-native-nvfp4-images"></a>
### CUDA native NVFP4 images
Shared CUDA core and Qwen builds select CUDA images through
`CMAKE_CUDA_ARCHITECTURES` and `STRIX_CUDA_NVFP4_ARCHITECTURES`. The latter
defaults to `120a`. Set it empty to build without native FP4 instructions.
For example, configure with `-DCMAKE_CUDA_ARCHITECTURES=89-real` and
`-DSTRIX_CUDA_NVFP4_ARCHITECTURES=` for a portable Ada build. The
`121a` native image is an explicit build choice. The launch contract checks
for an image matching the current compute capability before an NVFP4 kernel
can run. Compilation of an image supplies no device quality or timing receipt.
The shared build rules live in `cmake/StrixCudaArchs.cmake`.
### Captured decode graph contracts
The CUDA decode catalog and the native launchers share host geometry plans for the
covered operator families. Debug and test capture compares a bound kernel's
grid, block and dynamic shared memory with the native node before installation.
The physical program also checks command kind, dependencies and node count.
A device-specific shared-memory budget is part of the transition plan.
Scalar and width runners share the submission order. They record on a cache
miss, upload a fresh descriptor on each use and launch exactly once. A
linear inclusive verify window requires consecutive positions from one slot,
the declared parent/ancestor chain and matching valid bits. Each window binding
names its convolution history, tape, tap plane, tape stride and head form.
Changing a captured destination invalidates that width. A launch error reaches
the owner because some work may already have been submitted.
The route resolver matches verification, taps, single-row sampling and sampled
verification independently. The Inkling CUDA CLI uses those requirements when
selecting its decoder. The shared CLI also checks the verification interface
on the loaded decoder before starting forced speculation.
Host tests exercise two physical bindings over stable fake allocations, replay
different tokens and positions, move tape storage and compare a partial commit
with an eager forward walk. Opaque stream capture can inspect native kernels
and transfer nodes. Checking a kernel against an independent predicted shape
requires a declared leaf. Device token, logit and state qualification is recorded
separately for each binding.
<a id="strixpack-mapped-host"></a>
## Mapped Strix pack v3
The v3 writer streams one matrix and records per-tensor coding metadata and SHA-256. The host reader checks only
requested payloads and reuses read-only mapped views. Whole-file verification is explicit. V2 readers and writing
defaults retain the established sidecar contract. The grouped CPU bank caches each routed expert projection and can
warm experts in descending route-count order. The mapped organization preserves packed bytes. SP4, SP3 and SP2
conversion changes the source weights and requires explicit opt-in. See [the user guide](engine/strix-pack.md).
| Engine | V3 mapped projection | Expert-granular loading |
|---|---|---|
| Inkling 2 Mini | Explicit CPU option for bound projections | Physical banks reuse mapped expert projections across visits |
| Qwen3.8 Flash-Next | Shared host API | Device binding pending |
| Qwen3.8 27B | Shared host API | Dense model |
| DeepSeek V4.1 Flash | Shared host API | Device binding pending |
| GLM 5.3 Flash | Shared host API | Device binding pending |
| MiniMax M3.1 Flash | Shared host API | Device binding pending |
| Hy4 Flash | Shared host API | Device binding pending |
| Nemotron 3.5 Bolt E4B | Shared host API | Dense model |
<a id="arbiter-cold-episode"></a>
## Speculation arbiter: cold passes are left out of the probe episode
**Engine:** `shared`. **Control:** none (ArbiterConfig::cold_walls > 0 with probe_loss > 0). **Default:** on wherever both are set (today: the serial generation CLI with learned walls).
A probe episode's realized net leaves out the first wall of every window width (a capture or first-touch wall is neither a price nor the drafter's loss): before, the capture walls of an unlucky opening closed the episode and paced the next probe beyond the request.
- **Shared home:** src/spec/selector/drafting.cpp, include/strix/spec/selector/drafting.hpp
- **Tier and regime:** EXACT, FAST, QUALITY, TURBO; speculative decode
- **Exactness evidence:** EXACT: the arbiter only chooses windows; emitted ids are the target's picks. q62 ids equal in all 7 arms. Host: strix-spec-drafting-tests cold_episode_tests (4 seeds, measured q53 opening and cold walls: >= 90 % model passes after the cold opening).
- **Off switch:** cold_walls = 0 (every wall counts) or STRIX_SPEC_PROBE_LOSS=0 (fixed re-probe interval)
- **Measured gain:** q62 (RTX PRO, Inkling 2 Mini CUDA CLI EXACT 256 tokens, code, window programs on): 170.81 / 169.28 tok/s with 51 model passes (201/342); the q53 / q60 runs before the fix collapsed to 4 / 6 model passes (93.13 / 107.52 tok/s) when the first-capture walls of an unlucky opening closed the episode.
- **Preconditions:** learned walls (learn_costs) with cold_walls > 0 and a charged probe_loss
| Model | Binding |
| --- | --- |
| Qwen3.8 Flash-Next MoE | unchanged: no probe_loss row (fixed re-probe interval) |
| Qwen3.8 27B dense | unchanged: no probe_loss row (fixed re-probe interval) |
| DeepSeek V4.1 Flash | unchanged: no probe_loss row (fixed re-probe interval) |
| GLM 5.3 Flash | unchanged: no probe_loss row (fixed re-probe interval) |
| MiniMax M3.1 Flash | unchanged: no probe_loss row (fixed re-probe interval) |
| Inkling 2 Mini | bound: CUDA CLI --speculation auto (probe_loss 0.015, cold_walls 1) |
| Hy4 Flash | unchanged: no probe_loss row (fixed re-probe interval) |
| Nemotron 3.5 Bolt E4B | unchanged: no probe_loss row (fixed re-probe interval) |

<a id="inkling2-device-sampled-rows"></a>

## CUDA CLI sampled rows on the device

**Engine:** `inkling2-mini`. **Control:** STRIX_SAMPLE_PATH=host (off switch). **Default:** on (CUDA CLI, token sampling, step program route).

A sampled CLI row is drawn on the device by the shared sampler (one 4-byte reply) instead of copying the 201K-float row to the host and transforming it there.

- **Shared home:** src/serve/serial_generation_cli.cpp (SerialGenerationDecoder::decode_sampled), strix/cuda/token_sampling_device.hpp; src/inkling2 binding
- **Tier and regime:** EXACT, FAST, QUALITY, TURBO; CUDA CLI sampled decode
- **Exactness evidence:** Same draws within these limits: a row with at most 2,048 entries after cutoff and top-k (device_top_p_candidates) runs one workgroup with sequential sums in token id order, the host TokenSampler's CDF. Larger rows use fixed parallel sums (no top-p) or mass quantiles in rank-key order (top-p): at a CDF boundary the device may pick the adjacent token, and the device rank key orders +0 above -0 where the host ties both zeros by token id. Greedy rows are unaffected. STRIX_SAMPLE_PATH=host where the host CDF is required. q59: ids Sd == Sh == Sd2 == Sh2 == q56 So (T 0.7 seed 7); greedy G == q46 R0. Host: strix-serial-generation-cli-tests (device decision path), strix-token-sampling-device-plan-tests (2,048 boundary pinned, host boundary oracle), strix-token-sampling-host-path-tests (STRIX_SAMPLE_PATH=host selects the host sampler); device: token_sampling_device_cases (6,144-entry rows past the boundary).
- **Off switch:** STRIX_SAMPLE_PATH=host
- **Measured gain:** q59 (RTX PRO, CLI EXACT 256 tokens, code, T 0.7 seed 7): 94.06 / 93.90 tok/s on the device vs 91.95 / 91.97 host (+2.2 %); greedy 97.78.
- **Preconditions:** CUDA build with the step program route; a sampled request (temperature > 0)

| Model | Binding |
| --- | --- |
| Qwen3.8 Flash-Next MoE | not bound: the CLI samples on the host |
| Qwen3.8 27B dense | not bound: the CLI samples on the host |
| DeepSeek V4.1 Flash | not bound: the CLI samples on the host |
| GLM 5.3 Flash | not bound: the CLI samples on the host |
| MiniMax M3.1 Flash | not bound: the CLI samples on the host |
| Inkling 2 Mini | bound: CUDA CLI step program route |
| Hy4 Flash | not bound: the CLI samples on the host |
| Nemotron 3.5 Bolt E4B | not bound: the CLI samples on the host |

<a id="inkling2-served-lone-lane-spec"></a>

## Server (HIP and CUDA): lone-lane speculation on the command line's speculator step

**Engine:** `inkling2-mini`. **Control:** server --speculation auto|off (resolved speculation auto). **Default:** on for HIP and CUDA serving when the resolved speculation is auto (DSpark drafter when the model's MTP sidecar is found, else lookup drafts), while one lane is live (max_live 1); two or more live lanes take the cohort round (one-row route).

While one lane is live, the HIP and CUDA servers run the command line's speculator step for it (same drafter setup, arbiter and verify windows as the CLI's auto); two or more live lanes take the cohort round. One strix-lane-spec line per finished request carries the lane's receipt.

- **Shared home:** src/serve/cohort_decode.cpp (LaneSpeculator, strix-lane-spec receipt), src/spec/selector/drafting.cpp; src/inkling2/inkling2_mini_serve.cpp binding
- **Tier and regime:** EXACT, FAST, QUALITY, TURBO; HIP and CUDA served decode, one live lane
- **Exactness evidence:** EXACT: the lone lane verifies every window on the target (LaneSpeculator: the command line's drafter setup, arbiter and verify windows; DSpark drafter on slot 0); sampled lanes draft nothing (max_draft 0). q65: served code C1 ids == CLI Ac 2/2; served C1 == q45 8/8; C8 == C1 8/8 x3. HIP (gfx1151, one node, 11-27, build 229647315f): served ids == CLI auto == CLI --speculation off, 256/256, code and prose, EXACT / FAST / TURBO; 8-slot server C1 / C2 / C4 / C8 ids equal with speculation on and off (t2). Host: strix-cohort-lane-speculation-tests, strix-fixed-kv-cohort-tests, inkling2-mini-serve (both backends bind the lone-lane speculator).
- **Off switch:** --speculation off (every lane on the one-row route)
- **Measured gain:** q65 (RTX PRO, Inkling 2 Mini CUDA server EXACT, 656-token code prompt, --speculation auto): C1 172.71 tok/s = 0.966x the command line's 178.83 at the same effort (q63 before the slot 0 tape fix: 0.56x); C8 median 215.4 tok/s. The 0.98 served/CLI band is not reached (1.4 points short); the remaining ~0.9 ms per step sits in the served step, not in the decisions (53 vs 51 model passes). HIP (Strix Halo gfx1151, one node, 11-27, build 229647315f, 660-token code / 1,879-token prose chat prompt, 256 tokens): served C1 EXACT 48.96 / 48.81 tok/s vs CLI auto 48.92 (1.00x; the campaign build served 25.9 = the context-draft route), FAST 48.76 / 48.25 vs 48.92 (0.99x), TURBO 48.82 / 48.65 vs 47.78 (1.02x); prose 29.19 vs CLI 29.36 and served plain 29.34 (the shared arbiter keeps prose at the plain rate); C2..C8 unchanged (lone lane only): C8 48.49 vs 48.36 with speculation off (t2).
- **Preconditions:** HIP or CUDA build, resolved speculation auto, exactly one live lane; the model drafter on slot 0 only (another slot, or slot 0 after a grouped forward, drafts lookup-only)

| Model | Binding |
| --- | --- |
| Qwen3.8 Flash-Next MoE | not bound: no served lane speculator |
| Qwen3.8 27B dense | not bound: no served lane speculator |
| DeepSeek V4.1 Flash | not bound: no served lane speculator |
| GLM 5.3 Flash | not bound: no served lane speculator |
| MiniMax M3.1 Flash | not bound: no served lane speculator |
| Inkling 2 Mini | bound: HIP server (11-27, build 229647315f) and CUDA server (q65), one live lane |
| Hy4 Flash | not bound: no served lane speculator |
| Nemotron 3.5 Bolt E4B | not bound: no served lane speculator |

<a id="expert-promotion-budget"></a>

## Explicit expert promotion budget (tiered residency)

**Engine:** `shared`. **Control:** `--expert-promotion-mib N` / `STRIX_EXPERT_PROMOTION_MIB=N` (0 = the seed only). **Default:** off (the planner's own per-step upload budget).

A hard cap, after initialization, on the expert bytes the residency planner promotes to the card per step; it overrides the planner's own upload budget.

- **Shared home:** src/residency/expert_residency.cpp (resolver), include/strix/residency/expert_residency.hpp (Planner)
- **Tier and regime:** every tier; tiered expert residency only (a card smaller than the model)
- **Exactness evidence:** EXACT: residency moves only change where an expert's bytes are read from. Unset, the resolver, the planner and the effective-config JSON are unchanged (legacy JSON test; CLI and environment parity test).
- **Off switch:** leave `--expert-promotion-mib` and `STRIX_EXPERT_PROMOTION_MIB` unset
- **Measured gain:** unmeasured.
- **Preconditions:** tiered expert residency.

| Model | Binding |
| --- | --- |
| Qwen3.8 Flash-Next MoE | bound: CUDA tiered residency (strix-cuda-qwen-serve, qwen_decode_bench) |
| Other engines | not bound: no tiered expert residency |

<a id="pair-price-layer-decode"></a>

## Pair planner: serial decode pricing of layer-owned stages

**Engine:** `shared`. **Control:** `STRIX_PAIR_PRICE_LAYER_DECODE=1` (`pair::chain` `Request::price_layer_owned_decode`). **Default:** off.

When no device holds the whole model, the pair planner can price the serial decode of layer-owned stages with each stage's own rate and both link directions, so the cut it picks also accounts for decode, not only prefill.

- **Shared home:** include/strix/pair/chain.hpp
- **Tier and regime:** every tier (placement only); pairs with layer-owned state, the decoder is the last stage
- **Exactness evidence:** EXACT: the price only ranks candidate cuts; every stage runs the same arithmetic. Off, the admission and the choice are unchanged (host test strix-pair-chain-tests).
- **Off switch:** leave `STRIX_PAIR_PRICE_LAYER_DECODE` unset
- **Measured gain:** unmeasured.
- **Preconditions:** a pair where no device holds the whole model.

| Model | Binding |
| --- | --- |
| Qwen3.8 Flash-Next MoE | bound: HIP pair app (strix-hip-qwen35-pair), opt-in |
| Other engines | not bound: their own pair plans or one node |

<a id="inkling2-chat-default-effort"></a>

## Chat default reasoning effort from the model file (command line = server)

**Engine:** `inkling2-mini`. **Control:** models/inkling2-mini.toml [chat] reasoning_effort; a request's own reasoning_effort overrides it. **Default:** none for the command line (--messages) and the server; before, the command line rendered an absent effort as 0.9.

**User-visible change:** the command line output for the same `--messages` prompt changes. A chat request that names no reasoning effort is rendered with the model file's default (`none`) by both front ends; earlier builds of the command line rendered it as 0.9 (`high`), so the prompt ids, and therefore the generated text, differ from those builds. Name `reasoning_effort` in the request to keep a specific effort.

- **Shared home:** src/serve/inkling2_chat.cpp (effort_text), models/inkling2-mini.toml [chat]
- **Tier and regime:** every tier; command line --messages and served chat
- **Exactness evidence:** Changes the prompt, not the arithmetic: a --messages request without reasoning_effort now renders effort 0 (none), as the server does, so its prompt ids and its command line output differ from earlier builds for the same input; the same request renders the same ids through both front ends (inkling2-mini-chat-test parity). Reference rows rebased to the new default: q65 command line code auto 178.83 / plain 97.51 tok/s (656 prompt tokens), prose auto 98.76 / plain 102.12 (478 prompt tokens); served C1 code ids == command line Ac.
- **Off switch:** name the effort in the request: reasoning_effort "high" (0.9) renders the earlier command line prompt
- **Measured gain:** none claimed (front-end parity); speed references at the new default: q65 as above
- **Preconditions:** chat input (--messages or the server's chat endpoint) that names no reasoning_effort

| Model | Binding |
| --- | --- |
| Qwen3.8 Flash-Next MoE | not applicable: no reasoning_effort chat field |
| Qwen3.8 27B dense | not applicable: no reasoning_effort chat field |
| DeepSeek V4.1 Flash | not applicable: no reasoning_effort chat field |
| GLM 5.3 Flash | not applicable: no reasoning_effort chat field |
| MiniMax M3.1 Flash | not applicable: no reasoning_effort chat field |
| Inkling 2 Mini | bound: command line and server read [chat] reasoning_effort |
| Hy4 Flash | not applicable: no reasoning_effort chat field |
| Nemotron 3.5 Bolt E4B | not applicable: no reasoning_effort chat field |

<a id="g4-int8-global-kv-shadow"></a>
### Int8 global KV shadow for decode attention at depth (shared shadow trait)
Nemotron 3.5 Bolt E4B global layers, `STRIX_G4_DECODE_ATTN=g4-dattn-f2` (TURBO band rows from 8K; explicit option elsewhere). TURBO default on gfx1151 for runs whose prompt has 8,192..65,536 tokens at one live request: the one-prompt CLI (strix-gemma4 decode with --ids, or --prompt with --tokenizer) spells its decode regime before the device backend is built; the server resolves the same band rows (8K x1.089, 32K x1.460, 64K x1.819) per request at admission with the same resolve call and regime (prompt length, live request count), the stream carries its own form and the shared attention pass attends each run of equal-form rows with its own kernel (requests of different forms share a pass; the exact kernel is unchanged). Below 8K (256..2K within noise), past 64K, with several live requests, CLI chat / fixture runs and an explicit STRIX_G4_DECODE_ATTN keep the exact attention (or the explicit value). A TURBO server charges the shadow of the largest context in the stream work bound and allocates each stream mirror lazily, only for requests that selected the band. The startup line "gemma4 decode attention identity ..." and the profile JSON state the KV read precision in use. Gate v2 decode (REF exact, NULL one FP16 ulp on the anchor embedding, 128 teacher-forced held-out rows per case): 2K 1,536 rows KL 0.0030 top-1 0.986 dNLL +0.0038; 8K 1,152 rows 0.0029 / 0.985 / +0.0041; 32K 1,024 rows 0.0032 / 0.987 / +0.0042; 64K 1,024 rows 0.0019 / 0.981 / -0.0003: TURBO PASS in every band, FAST FAIL (single windows exceed dNLL 0.01 under the null-capped se). The decode attention reads int8 groups of 16 features with one FP16 scale (the shared int8-g16 shadow form) instead of the FP32 cache: 16,128 instead of 57,344 bytes per position over the seven global layers. C1 decode, Q4_K_M, `fast`, drafting off, one node, fresh process per run, ABBA: 2K 46.06 -> 48.31, 8K 41.65 -> 45.34, 32K 29.60 -> 43.21, 64K 21.18 -> 38.52 tok/s. Changes logits; each arm is deterministic. The shadow is kept beside the FP32 cache (+603,979,776 bytes per 64K stream, charged in the stream work bound). The reader trait lives in `src/attn_core/shadow_kv_read.hpp`, the split-K plan in `include/strix/attn/split_decode_plan.hpp`. The server prints `g4-dattn-f2: resolved per request with the CLI band rows (...)` at start when the TURBO tier selects it per request, and the receipt of each request names the form it ran (`"decode_attention": "exact"` or `"g4-dattn-f2"`): the KV read precision of a request is never implicit. Off switch: `STRIX_G4_DECODE_ATTN=exact`.
Engine matrix: inkling2-mini=not bound (8 full-context BF16 visits, -44 % bytes with an 8-bit shadow), qwen3.8-flash-next=own kv-int8-tok-v1 (opt-in; selected reads capped at 2,051 tokens), qwen3.8-27b=not bound (16 full-attention BF16 layers, -44 % bytes with an 8-bit shadow), deepseek-v4.1-flash=unaffected (FP8 / FP4 KV), glm-5.3-flash=unaffected (2,048 selected latents), minimax-m3.1-flash=unaffected (2,048 selected positions; index-key scan only), hy4-flash=unaffected (2,048 selected latents), nemotron-3.5-bolt-e4b=affected.

<a id="row-share-attention-rows-past-the-table"></a>
## Row-share attention: windows past the table (the 64-row EXACT prefill windows)

**Engine:** `shared`. **Control:** STRIX_DECODE_ATTN_ROW_SHARE=0 (main schedule for every window). **Default:** ON in every tier (HIP devices with a measured row-share table: gfx1151)

The exact decode attention walks the K/V prefix once per block for `pairs` (row, q head) pairs. Its device table holds rows 1-16; a longer window (the 64-row EXACT prefill windows) used to fall back to one pair per block, so every one of the 64 x 6 pairs of a kv head re-read the whole prefix: the quadratic term of EXACT prefill at long context. Windows past the table now take the table's last row form (3 pairs per block on gfx1151), the row the CUDA walk cap already reads.

- **Shared home:** include/strix/attn_row_share.hpp (plan_table); HIP kernel bodies src/attn_core/dense_decode.hpp
- **Tier and regime:** EXACT, FAST, TURBO (every window of 17+ rows on the exact decode attention)
- **Exactness evidence:** Bitwise: per (row, q head) pair the one-pair arithmetic in the same order, the form only shares K/V loads. gfx1151 rows test: every form BITWISE to v0 at 17 and 64 rows (1K, 33K). Qwen 27B EXACT-64: 2,048-token tail dump == qwen_night EXACT reference (7f299303814221f5); a whole 32,768-token EXACT-64 prefill == the segmented main-schedule reference bit for bit (1,024 rows, f6e1a51d016d54c2).
- **Off switch:** STRIX_DECODE_ATTN_ROW_SHARE=0
- **Measured gain:** gfx1151 no-model bench, 64 rows x 16 layers (ms per window): 512 7.8 -> 6.8, 2K 72 -> 27, 8K 487 -> 115, 32K 4,528 -> 604, 64K 10,561 -> 2,317. Qwen 27B EXACT TTFT (one node, cold): 8,192 68.07 -> 46.74 s (same binary, off switch), 24,576 534.4 -> 197.6 s, 32,768 996.5 (segmented) -> 299.5-302.4 s; decode unchanged (1-row windows already in the table: 12.86 / 13.21 tok/s at 8K).
- **Preconditions:** HIP build; a measured row-share table for the device and head shape (gfx1151, 20 WGP, GQA 6 x 4 kv, head dim 256); windows of 17 or more rows on the exact decode attention (EXACT prefill windows; FAST outside its window bands).

| Model | Binding |
| --- | --- |
| Qwen3.8 Flash-Next MoE | not bound: its HIP attention does not walk windows through attn_core::dense_decode (only the Qwen 27B dense HIP engine does) |
| Qwen3.8 27B dense | bound: HIP decode and speculative apps on one GPU (table kv 4; 64-row EXACT prefill windows); tensor-parallel ranks (kv 2 per rank) have no table and keep the main schedule: same bits, no gain |
| DeepSeek V4.1 Flash | not bound: its HIP attention does not walk windows through attn_core::dense_decode (only the Qwen 27B dense HIP engine does) |
| GLM 5.3 Flash | not bound: its HIP attention does not walk windows through attn_core::dense_decode (only the Qwen 27B dense HIP engine does) |
| MiniMax M3.1 Flash | not bound: its HIP attention does not walk windows through attn_core::dense_decode (only the Qwen 27B dense HIP engine does) |
| Inkling 2 Mini | not bound: its HIP attention does not walk windows through attn_core::dense_decode (only the Qwen 27B dense HIP engine does) |
| Hy4 Flash | not bound: its HIP attention does not walk windows through attn_core::dense_decode (only the Qwen 27B dense HIP engine does) |
| Nemotron 3.5 Bolt E4B | not bound: its HIP attention does not walk windows through attn_core::dense_decode (only the Qwen 27B dense HIP engine does) |

<a id="qwen-27b-prefill-window-32k"></a>
## Qwen 27B HIP: 512-row prefill window up to 32,768 tokens, tensor-parallel ranks and the speculative app

**Engine:** `qwen`. **Control:** --profile fast|turbo (band rows); --wide N / --wide-exact N (decode), --prefill-rows N / --prefill-exact (spec). **Default:** ON in FAST and TURBO inside the gated bands (64..32,768 tokens), whole-model prefill (one rank or each --tp-rank), IU4 g64 pack, one lane

FAST and TURBO prefill a Qwen 27B prompt with the 512-row IU4 window inside the gated bands, now up to 32,768 tokens, in the decode app, on each rank of the tensor-parallel decode (every rank prefills the whole prompt) and in the speculative app, all through one resolver and one band ladder.

- **Shared home:** include/strix/profiles/qwen_dense_hip.hpp (band rows through the shared resolver, bind_band_receipts)
- **Tier and regime:** FAST, TURBO
- **Exactness evidence:** Lossy FAST lever: gate v2 PASS per class at 32,768 (cuts 32,768 + 32,256, 1,022 rows per class): prose KL 0.00006 top-1 0.9971, code 0.00004 / 0.9961, structured 0.00001 / 1.0000, pooled dNLL -0.00027. EXACT unchanged (2,048-token state-resumed tail == reference). FAST default dump at 32,768 == the gated window arm.
- **Off switch:** --profile exact, or an explicit window option
- **Measured gain:** One gfx1151 node: TTFT 32,768 996.5 s (EXACT-64, the previous route) -> 61.5 s default (62.35 s warm window); tensor-parallel pair 8,192: 68.9 -> 16.1 s per rank, same generated ids; spec app --prefill-bench 8192 67.8 -> 12.7 s. 65,536 (explicit --wide 512, no band): 147.7 s. Decode unchanged: 13.21 / 11.47 / 10.74 / 8.65 tok/s at 8K / 24.6K / 32K / 64K.
- **Preconditions:** gfx1151, IU4 g64 pack, whole-model prefill, one lane, known execution; prompt inside a band.

| Model | Binding |
| --- | --- |
| Qwen3.8 Flash-Next MoE | not bound: other engine and prefill route (its own band rows) |
| Qwen3.8 27B dense | bound: HIP decode app, --tp-rank ranks, speculative app (this row) |
| DeepSeek V4.1 Flash | not bound: model-specific gate rows |
| GLM 5.3 Flash | not bound: model-specific gate rows |
| MiniMax M3.1 Flash | not bound: model-specific gate rows |
| Inkling 2 Mini | not bound: model-specific gate rows |
| Hy4 Flash | not bound: model-specific gate rows |
| Nemotron 3.5 Bolt E4B | not bound: model-specific gate rows |

<a id="minimax-serve-host-route-default"></a>

## MiniMax serving: host pair route by default

**Engine:** `minimax`. **Control:** strix-minimax-serve / rank --transport (default usb4-auto: the host pair route); --transport usb4gpu for GPU-direct. **Default:** host route (usb4-auto) for serving and ranks in every tier; GPU-direct only on an explicit --transport usb4gpu

The MiniMax server was the only pair server whose default transport was GPU-direct (usb4gpu); DeepSeek and GLM serve on usb4-auto. Every MiniMax pair receipt ran on the host route.

- **Shared home:** src/minimax/engine/mm_defaults.cpp (Cli::transport, parse_cli); src/minimax/serve/session_service.hpp
- **Tier and regime:** EXACT, FAST, TURBO; pair serving and ranks
- **Exactness evidence:** Transport only, same arithmetic: on the 2x1x40 USB4 layout (GPU-direct streams present) the host and direct routes give identical 8K served output (receipt M3D); on layout 1 (USB4 host 2x2x40) a usb4gpu request already fell back to the host route, so the effective route there does not change. Session cache: serve/usb4-auto/fixed-width-one-session-v1 is the only route qualified for the session cache, so with this default the server admits its session cache by default on layout 1 too (the former usb4gpu request fell back to the host route without admitting it); session_cache_gate.sh: cache ON == OFF.
- **Off switch:** --transport usb4gpu (GPU-direct)
- **Measured gain:** 8K served TTFT on the 2x1x40 layout (receipt M3D, three runs): GPU-direct 17.33 / 17.39 / 17.36 s, host route 12.24 / 11.60 / 12.01 s (-31 %); decode equal; outputs identical. The new binary without --transport: 12.33 / 11.71 / 12.79 s, transport usb4-host, outputs identical. Layout 1: unchanged (it already ran the host route).
- **Preconditions:** MiniMax pair serving or ranks (world 2) over USB4. Measured layouts: usb4-host 2x2x40 (layout 1, every earlier MiniMax pair receipt) and 2x1x40 (two cables, one host stream each, GPU-direct present).

| Model | Binding |
| --- | --- |
| Qwen3.8 Flash-Next MoE | not bound: no MiniMax transport default |
| Qwen3.8 27B dense | not bound: no MiniMax transport default |
| DeepSeek V4.1 Flash | already usb4-auto by default (serving) |
| GLM 5.3 Flash | already usb4-auto by default (serving) |
| MiniMax M3.1 Flash | bound: serving and ranks default to the host route |
| Inkling 2 Mini | not bound: no MiniMax transport default |
| Hy4 Flash | not bound: no MiniMax transport default |
| Nemotron 3.5 Bolt E4B | not bound: no MiniMax transport default |

<a id="glm-pf-wmma-2x1x40"></a>

## GLM FAST prefill band on the 2x1x40 USB4 host layout

**Engine:** `glm`. **Control:** data row usb4-host-2x1x40 in kMeasuredPrefillLayouts (include/strix/glm_pair_profile_table.hpp); STRIX_GLM_PF_WMMA. **Default:** FAST / TURBO pair prompts inside the pf_wmma band (2,049..8,192 tokens) also run the bundle on the usb4-host-2x1x40 layout (two cables, one host stream each, 40 Gb/s, no direct); before, that layout declined to the exact cores. Layouts with GPU-direct streams or one cable keep the exact cores.

The GLM FAST prefill band ([glm-pf-wmma-x](#glm-pf-wmma-x)) is admitted per measured link layout; the list is data. The 2x1x40 layout joins layout 1 with a lower-edge receipt.

- **Shared home:** include/strix/glm_pair_profile_table.hpp (classify_link, kMeasuredPrefillLayouts)
- **Tier and regime:** FAST, TURBO; pair prefill, 2,049..8,192 tokens
- **Exactness evidence:** FAST: the pf_wmma bundle with the same bundle and exchange bits as its gated arm (gate and identity of glm-pf-wmma-x). Layout 1 is byte-identical to before: prefill_settings(layout 1) equals the former constants (glm_rank_defaults_common_cpu_tests). The 2x1x40 layout has its own execution key.
- **Off switch:** STRIX_GLM_PF_WMMA=0 or --profile exact; a layout outside kMeasuredPrefillLayouts keeps the exact cores
- **Measured gain:** Pair CLI ABAB at the 2,049-token lower edge on 2x1x40 (receipt G4B, earlier binary): exact cores 3.821 / 3.824 s, band 2.777 / 2.775 s (x1.377; layout 1: x1.37). The 8,192-token upper edge is not timed on 2x1x40 (its 8,192-row admission needs about 113 GiB per rank; that node had 101 GiB): the band's upper edges are timed on layout 1 only, and one host stream per cable may change the result at long prompts.
- **Preconditions:** GLM pair (world 2), --profile fast or turbo, a layout listed in kMeasuredPrefillLayouts (usb4-host-2x2x40, usb4-host-2x1x40), a prompt inside the band; 2x1x40 timed at the lower edge only.

| Model | Binding |
| --- | --- |
| Qwen3.8 Flash-Next MoE | not bound: no GLM prefill layout list |
| Qwen3.8 27B dense | not bound: no GLM prefill layout list |
| DeepSeek V4.1 Flash | not bound: no GLM prefill layout list |
| GLM 5.3 Flash | bound: layout data row in kMeasuredPrefillLayouts |
| MiniMax M3.1 Flash | not bound: no GLM prefill layout list |
| Inkling 2 Mini | not bound: no GLM prefill layout list |
| Hy4 Flash | not bound: no GLM prefill layout list |
| Nemotron 3.5 Bolt E4B | not bound: no GLM prefill layout list |

<a id="moe-r1-union-hip-plan"></a>
## HIP microscaled R1 plan: one weight read per routed expert for 8+ cohort rows

**Engine:** `shared`. **Control:** STRIX_MOE_R1_UNION (read once) or the expert_union parameter of microscaled_r1::launch / launch_rows. **Default:** The HIP per-row path batches the one-row kernels for NVFP4 and MXFP8. It declines the alternate multi-row schedules when `STRIX_MOE_R1_WHOLE_EXPERT=0`. With `STRIX_MOE_R1_WHOLE_EXPERT=1`, launch() takes the whole-expert tile only for a verify window of 2..7 rows; cohort row chunks keep the per-row kernels. CUDA takes the shared union plan with `STRIX_MOE_R1_UNION=1` and is pending device qualification.

A served cohort pass routes R rows x 8 slots; at C8 the 64 assignments fall on about 44 distinct experts. The rows kernels read and decode an expert once per assignment and round each input per wave. The plan's gate_up union reads and decodes each chunk of an expert's weights once for all rows routed to it (up to 4 rows per pass: 8 inputs of accumulators spill on gfx1151), with the pass rows rounded once to BF16 codes in LDS (4 codes of padding per chunk: one bank pair per lane). The down projection keeps the rows kernel in nvfp4 (the union down is slower there) and runs the union in mxfp8.

The CUDA body shares each packed load among up to four inputs in registers. For higher fanout it stages the packed tile in shared memory once and reuses it for subsequent groups of inputs. The CUDA bench `cuda_core_moe_r1_route_union_bench` checks both expert formats and accepts recorded router calls with `--routes FILE`.

- **Shared home:** src/moe_core/microscaled_r1.hpp (decode_chunk_inputs, stream_inputs, dot_inputs_streamed, gate_up_union, launch)
- **Tier and regime:** HIP union admission suspended for NVFP4 and MXFP8 pending bitwise qualification. The original regime was multi-request decode with 8..16 rows per MoE launch.
- **Exactness evidence:** Earlier device checks matched activations, outputs and served token IDs. The non-finite tail-row fixture exposed activation differences at 8 and 9 rows. The HIP per-row fallback uses the same compiled gate-up and down-combine kernels as the one-row launch.
- **Off switch:** STRIX_MOE_R1_UNION=0
- **Measured gain:** Historical union measurements at R=8 with served routes gave 1,210 to 1,043 us for NVFP4 and 2,351 to 1,933 us for MXFP8 per no-model visit. Served Inkling 2 Mini C8 went from 95.4 to 88.8 ms per pass and from 52.01 to 55.24 tok/s aggregate. Timing for the current fallback is pending.
- **Preconditions for the HIP union candidate:** Microscaled expert matrix, 8..16 rows per launch, and input rows of whole chunks aligned to eight bytes for LDS staging. Other rows use global loads.

| Model | Binding |
| --- | --- |
| Qwen3.8 Flash-Next MoE | not bound: experts are not microscaled R1 matrices |
| Qwen3.8 27B dense | not bound: dense model |
| DeepSeek V4.1 Flash | not bound: experts are not microscaled R1 matrices on HIP |
| GLM 5.3 Flash | not bound: experts are not microscaled R1 matrices on HIP |
| MiniMax M3.1 Flash | not bound: experts are not microscaled R1 matrices on HIP |
| Inkling 2 Mini | served cohort passes use the one-row kernels on the HIP NVFP4 and MXFP8 per-row path |
| Hy4 Flash | not bound: experts are not microscaled R1 matrices on HIP |
| Nemotron 3.5 Bolt E4B | not bound: experts are not microscaled R1 matrices on HIP |
<a id="inkling-hip-served-lanes"></a>

## Inkling 2 Mini HIP: served cohort passes in lane mode

**Engine:** `inkling2`. **Control:** STRIX_INKLING_HIP_LANES. **Default:** on for every HIP cohort pass of 2..16 lanes.

A served cohort pass runs its lane-stateful stages (K/V and post convolutions, position-scaled clips and their rounding, cache store and attention) as one launch over the pass's lanes; each lane reads its slot, position and id from the pass's step block.

- **Shared home:** include/strix/exec/step_lanes.hpp (make_cohort_step), attn_core prepared GQA lane forms; Inkling binds them in MiniResidentDecoder::decode_slots_served
- **Tier and regime:** EXACT, FAST, TURBO; HIP multi-request decode
- **Exactness evidence:** EXACT: each lane keeps its one-row step bits. HIP cohort-lanes fixture, served route and incumbent body: logits, K/V rows and histories bitwise against each lane alone at widths 2 3 4 8 9 16 17 (12 steps); served C8 ids equal with the switch on and off.
- **Off switch:** STRIX_INKLING_HIP_LANES=0
- **Measured gain:** one gfx1151 node, strix-serve EXACT, 8 slots, 8 concurrent requests of 128 tokens, same binary: 8-row pass 103.5 -> 95.6 ms ((span 128 - span 32) / 96), aggregate with prefill 49.10 -> 51.73 tok/s (x1.054); one request unchanged (26.71 / 26.64 tok/s). Kernel trace: the lane-stateful stages were about 2,900 launches per 8-row pass.
- **Preconditions:** HIP, a cohort pass of at least two lanes, no host taps recorded (a recorded drafter tap keeps one launch per lane), at most 32 rows per step block.

| Model | Binding |
| --- | --- |
| Qwen3.8 Flash-Next MoE | not bound: its own HIP cohort (one shared scheduler pending) |
| Qwen3.8 27B dense | not bound: same Qwen route |
| DeepSeek V4.1 Flash | not bound: pair session, no lane cohort |
| GLM 5.3 Flash | not bound: pair app, no lane cohort |
| MiniMax M3.1 Flash | not bound: pair app, no lane cohort |
| Inkling 2 Mini | bound: HIP served passes and the incumbent cohort body (CUDA: cohort programs already in lane mode) |
| Hy4 Flash | not bound: own session service |
| Nemotron 3.5 Bolt E4B | not bound: no served cohort |

<a id="inkling-hip-served-head-wide"></a>
## Inkling 2 Mini HIP served cohort head: the EXACT screen holds the cohort width

**Engine:** `inkling2-mini`. **Control:** STRIX_INKLING_SERVED_HEAD_WIDE. **Default:** on (HIP served route).

A served one-pass cohort picks through the lanes form of the BF16 EXACT screened head only when the screen holds its rows.
The decoder sized the screen for one pass-1 group (the lanes whose activations fit one block's shared memory: 4 on gfx1151),
so an 8-lane pass read the full BF16 head (0.93 GB). The shared lanes head already runs several pass-1 groups as the fastest
grid dimension, so the groups read each plane row together; the screen is now sized for the served cohort width.

- **Shared home:** src/core/hip_screened_head.hpp (enqueue_lanes); binding in the Inkling decoder (admit_lanes_pick, mini_screen_lanes)
- **Tier and regime:** EXACT; served one-pass cohorts of 2..32 lanes
- **Exactness evidence:** each lane keeps its one-row screened pick; served ids equal with the switch on and off (C1, C2, C4, C8, two C8 reps per arm)
- **Off switch:** STRIX_INKLING_SERVED_HEAD_WIDE=0
- **Measured gain:** Served EXACT Inkling 2 Mini, gfx1151, 8 slots, one binary, three on/off pairs: C8 pass 89.6 -> 86.8, 88.1 -> 86.0, 87.1 -> 85.6 ms (mean -2.1 ms, -2.4 %); C1 / C2 / C4 unchanged within noise (26.64 / 35.33 / 44.31 vs 26.71 / 34.20 / 44.15 tok/s aggregate); ids equal.
- **Preconditions:** HIP served route, screened head bound, a one-pass cohort whose scores nobody reads, decode weights

| Model | Binding |
| --- | --- |
| Qwen3.8 Flash-Next MoE | not bound: no served cohort screened head on HIP |
| Qwen3.8 27B dense | not bound: no served cohort screened head on HIP |
| DeepSeek V4.1 Flash | not bound: no served cohort screened head on HIP |
| GLM 5.3 Flash | not bound: no served cohort screened head on HIP |
| MiniMax M3.1 Flash | not bound: no served cohort screened head on HIP |
| Inkling 2 Mini | bound: HIP served cohort passes (the CUDA cohort already sizes its screen for the cohort width) |
| Hy4 Flash | not bound: no served cohort screened head on HIP |
| Nemotron 3.5 Bolt E4B | not bound: no served cohort screened head on HIP |

<a id="inkling-cuda-co-forward"></a>
## Inkling 2 Mini CUDA served co-forward chunked prefill (FAST / TURBO, provisional)

**Engine:** `inkling2-mini`. **Control:** STRIX_INK_CO_FORWARD (lever `serve.chunked-prefill`). **Default:** provisional
FAST / TURBO default on CUDA (main decision 2026-12-05); HIP declines it; EXACT never runs it.

The served cohort decode stalled while one prompt at a time was prefilled in bounded slices: at C64 the prompts took
11.1 s of a 40 s run with every decoding lane waiting. The existing shared co-forward schedule carries prompt rows inside
the same forward as the decode rows under the step budget. Its FAST / TURBO columns are provisional and bind through a
CUDA startup-scope ladder row (kMiniCoForwardLadder, receipt kMiniCoForwardCudaReceipt). A startup-scope row also admits
its provisional column under the model preset that strix-serve resolves with (startup_admitted_column), so the server and
the command line bind the same cell; HIP prints a strix-decline/v1 line and keeps the serial prompt service.
The same rule binds the other provisional column with a startup-scope row, the CUDA TURBO block-scaled MoE decode
(STRIX_INK_MOE_BLOCK_SCALED_DECODE, main decision 2026-12-03), on the TURBO server as on the command line.

- **Shared home:** include/strix/profiles/inkling2_mini.hpp (mini_co_forward_requested, kMiniCoForwardLadder);
  include/strix/engine_profile.hpp (startup_admitted_column); callers src/inkling2/inkling2_mini_serve.cpp and
  src/inkling2/inkling2_mini_serve_device.hpp.
- **Exactness:** bit-changing class (FAST / TURBO only) until the mixed-workload identity receipt. Served ids were equal
  with and without it in every measured cell (C64 spec off 8d307dd9000f; spec on C8 / C32 / C64 equal per width).
- **Measured:** RTX PRO 6000 sm_120, FAST, C64 x256, speculation off: 462.6 -> 552.9 tok/s, prompt time 11.1 s -> 0.56 s.
  Speculation on, explicit =1 against unset: C32 +19 %, C64 +28 %. No integrated preset run yet; no speed claim beyond these cells.
- **Off switch:** STRIX_INK_CO_FORWARD=0.

<a id="inkling-hip-exact-drafter-selector"></a>
## Inkling 2 Mini HIP CLI: the MTP sidecar and DFlash 2 under the shared per-regime selector (every tier)

**Engine:** `inkling2-mini`. **Control:** `--dflash DIR|off`, `--dspark FILE|off`. **Default:** on (HIP, EXACT / FAST / TURBO, CLI resident route; per tier by model data).

With both drafters beside the checkpoint (the MTP sidecar and the `dflash2` block-diffusion directory), the HIP EXACT CLI
binds both and runs them under the shared per-regime selector, in every tier the model data names
(models/inkling2-mini.toml [drafter.policy.block_by_default] / [drafter.policy.block_wins_ties]; the block arm wins ties in all
three). CUDA (models/inkling2-mini.toml [drafter.policy.block_lead] cuda = 2): the block arm leads and the MTP sidecar is probed only while the block arm emits at most 2 tokens per pass; the block drafter binds by default in the same tiers. RTX PRO CLI, one request, 256 tokens, ids equal, vs the sidecar alone on the same binary: EXACT code 177.0 vs 177.2 (0.999x), prose 98.2 vs 98.4 (0.999x), reasoning 153.8 vs 144.7 (1.063x); FAST code 180.8 vs 177.3 (1.020x, 2 pairs), prose 99.2 vs 98.9 (1.003x); TURBO code 182.6 vs 178.8 (1.021x).

- **Shared home:** include/strix/spec/selector/arm_selector.hpp, src/serve/serial_generation_cli.cpp (chain_arms), include/strix/spec/draft/drafter_source.hpp; binding in apps/inkling2_mini_gpu_main.hpp
- **Tier and regime:** EXACT, FAST, TURBO; one-request CLI decode with speculation
- **Exactness evidence:** drafters only propose; ids equal with and without the selector (code and prose)
- **Off switch:** `--dflash off` or `--dspark off`
- **Measured gain:** gfx1151, 255 decode tokens: code 53.1 -> 61.0 tok/s (+14.8 %, two repetitions each), prose 29.3 -> 30.8 / 32.1 (+5.1..+9.6 %). FAST (SP4 attention + head image), 7 prompts (5 code, 2 prose) x 2 repetitions, selector vs the MTP sidecar alone: geomean 1.089x (min 0.978x) with ties to the block arm, 1.081x (min 0.956x) with ties kept by the sidecar; code sc / c1 / c2 / c3 / c5 47.8 / 51.1 / 44.0 / 48.6 / 46.4 vs 46.6 / 42.0 / 43.5 / 49.7 / 38.3, prose sp / p1 39.5 / 41.5 vs 37.7 / 36.0. An earlier FAST pair on another build (prose 41.2 -> 39.1 / 39.0) did not reproduce.
- **Preconditions:** HIP build, EXACT / FAST / TURBO, greedy auto speculation, both drafters present and valid

<a id="inkling-cuda-decode-split"></a>
## Inkling 2 Mini CUDA decode: one-row attention through the shared split-KV decode (FAST / TURBO default)

**Engine:** `inkling2-mini`. **Control:** lever `attn.decode.split@1` (`STRIX_INKLING_DECODE_SPLIT=0|1`). **Default:** on in FAST (TURBO inherits) on CUDA in its measured decode band (sm_120, one lane, 734..8,473 resident positions; elsewhere the tier below). A drafting load (block drafter or MTP sidecar) keeps the tier below: with a drafter the bit change moves the trajectory and the acceptance with it (block drafter, 5 prompts: 0.72x .. 1.20x, geometric mean 0.967x).

The resident CUDA decode step ran its 48 attention visits per token (24 layers, core loop 6..17 three times) through the
one-row prefill flash: 40.8 us per visit, 1.94 ms of a 9.45 ms critical path per token on the RTX PRO 6000. From the plan
crossover (position 256, two key chunks or more) the step program now binds the shared prepared split-KV decode instead
(catalog leaves PreparedFlashSplitBf16 / PreparedFlashSplitHostBf16), as a second captured graph keyed by the split bit.
Verify windows and cohort passes keep their lanes path.

- **Shared home:** include/strix/attention_split_plan.hpp, include/strix/cuda_core/attention.hpp; binding in src/inkling2/inkling2_mini_program_cuda.hpp, lever row in include/strix/profiles/inkling2_mini.hpp
- **Tier and regime:** FAST, TURBO; CUDA one-request decode (plain steps)
- **Exactness evidence:** bit-changing, never in EXACT; EXACT ids equal before and after. Gate v2 decode (FAST), 16 held-out prose windows of 2,048 ids, 1008 rows: replay KL 0.00015, top-1 0.998, dNLL -0.00005; free-running KL 0.00232, top-1 0.981, dNLL +0.00468 -> PASS (order null alone KL 0.00018)
- **Off switch:** `STRIX_INKLING_DECODE_SPLIT=0`
- **Measured gain:** RTX PRO 6000, one binary, 255 decode tokens, no speculation: code 98.1 / 97.6 -> 113.6 / 114.7 tok/s (1.16x / 1.17x), prose 102.5 -> 115.1 (1.12x); block drafter code 162.6 -> 161.2 (verify windows unchanged), prose 97.5 -> 110.1 (1.13x); explicit off vs on: 2,737 positions 89.4 -> 113.9 (1.27x), 8,473 positions 79.2 / 79.5 -> 112.1 / 111.5 (1.42x / 1.40x)
- **Preconditions:** CUDA sm_120 build with the step program, resident one-row decode at position >= 256, FAST or TURBO, a regime inside the kMiniLadder band row (one lane, 734..8,473 resident positions)

<a id="resident-cuda-batched-step"></a>
## CUDA resident batched decode step

Inkling binds the shared opt-in `resident-cuda-batched-step@2` plan on SM120 under FAST and TURBO.
Set `STRIX_RESIDENT_DECODE_STEP=1` at startup. The `strix-resident-decode-step/v2` receipt lists the
resolved arithmetic and execution members and their digest. Gate v2 and the served effective config
use the same receipt. Gate v2 accepts its pinned digest through `qual --resident-step-digest`. A KV layout that cannot execute the plan's row split emits a decline and uses
the ordered four-row layout.

The shared decoder keeps a greedy and a scored entry per physical decode width. Startup prepares the
greedy buckets within the resident slot budget. Set `STRIX_SERVE_COHORT_WARMUP=0` for lazy capture.
The plan defaults off. Composite Gate v2 and first-wave and steady-wave timing are pending.

<a id="cuda-step-attention-split"></a>
## CUDA resident decode step: row-stable split attention (FAST / TURBO default, Gate v2 PASS)

**Engine:** `inkling2-mini` (shared resolver `src/serve/resident_attention_layout.hpp`, used by the CLI and the
service). **Control:** lever `attention.contiguous-step-split` (`STRIX_SERVE_CUDA_STEP_ATTN_SPLIT=0|1`).
**Default:** on in CUDA FAST and TURBO (startup ladder row `kStepAttentionSplitLadder`, backend `cuda`: served
FAST C1 decode 94.9 -> 99.8 tok/s, +5.2 %, inside a 5.6 % run-to-run spread; TURBO inherits the FAST cell). It runs
on contiguous BF16 KV (or an admitted paged form); `STRIX_SERVE_CUDA_STEP_ATTN_SPLIT=0` keeps the ordered layout. EXACT (and the quality alias)
never runs it. Under the resident decode step an unsupported KV layout emits a decline and keeps the ordered
four-row layout; otherwise an explicit `1` on paged or host-tail KV is ignored without a decline.
Paged BF16 takes the split wherever the lever resolves. Paged NVFP4 (`kv-nvfp4-g16-paged16-*`) and paged FP8
(`--kv fp8`, `kv-e4m3-e8m0-g32-token-rows-v1`: E4M3 codes with one E8M0 scale per 32 columns) take it only under the
resident decode step's attention member (`STRIX_RESIDENT_DECODE_STEP=1`, FAST or TURBO), until their own gate v2 and timing rows exist. The tile loader decodes each
8-column piece into the same BF16 tile (one form list, `attn::kv_grouped_rows::row_split_paged_form`), so for the same
K/V values the output matches contiguous BF16 bit for bit (`strix-step-lanes-fixture --paged-c1` / `--paged-fp8-c1`).
Contiguous FP8 and the unit-scale `fp8-e4m3` rows (linear only) keep the ordered layout.

The resident decode step splits each attention row over 64-key blocks with a fixed row recipe
(`contiguous-row-block64-split-bf16@2`), so the reduction order does not depend on the batch width.
On the RTX PRO 6000 C1 cell it cut the attention core from 5.26 to 1.89 ms per round. No end-to-end speed claim until the integrated preset run.

- **Shared home:** src/serve/resident_attention_layout.hpp (lever row `kStepAttentionSplitLevers`), src/attn_core/decode_lane_tile.hpp
- **Tier and regime:** FAST, TURBO (CUDA default by the startup ladder row); CUDA resident decode and verify steps on supported KV
- **Exactness evidence:** bit-changing, never in EXACT. Gate v2 decode, 12 cells on the RTX PRO 6000, FAST and TURBO, strict and null-floor reducers, replay and free-running: all PASS, no FAIL window. FAST pooled replay 4572 rows: KL 0.00009, top-1 0.9967, dNLL -0.00017 (se 0.00023), route flips 0.02 of the null (limit 1.5); free-running KL 0.00138, top-1 0.9878, dNLL -0.00058 (se 0.00087). Every class (prose-en 1016, prose-es 1143, code 1524, chat 889 rows) passes. Tightest window: free-running code32-g-2048, top-1 0.9528 (pass >= 0.9300). REF-vs-REF2 72 files, 0 differ.
- **Off switch:** `STRIX_SERVE_CUDA_STEP_ATTN_SPLIT=0`
- **Measured gain:** attention core 5.26 -> 1.89 ms per round (C1 cell); served FAST C1 decode +5.2 % (two AB pairs, +1.7 / +8.7 %, within noise); no integrated preset claim yet
- **Preconditions:** CUDA build with the resident decode step, FAST or TURBO, device-resident KV without a host tail

<a id="visit-cut"></a>
## Visit cut: row-local launches join their neighbours

`STRIX_VISIT_CUT=1` (default off, every tier, CUDA and HIP) applies the visit cut of
`src/exec/row_epilogue_plan.hpp`: the row-local launches of a layer visit join a neighbouring launch
instead of being launched on their own. Each fused body runs the inline functions of the launches it
replaces in their launch order, so the stored bits are those of the split chain. The switch is read
once per process and reported by `strix-visit-cut/v1`.

Sites bound today on a resident decode or verify window:

- `conv_window`: on a window of two or more rows of one sequence, the tape copy of the convolution
  input, the post convolution and its history commit are one launch
  (`core::causal_conv::launch_window_store`), at the attention site and at the MoE site of a visit.
  The residual add is part of that launch on both backends (`core::causal_conv::ResidualStore` keeps the
  operand order of the separate add).
- `attention_tail` (CUDA, windows of 2 to 32 rows; a CTA holds eight rows per row tile, one to four tiles): the output projection of the attention stage computes
  its sigmoid gate as the prologue of the BF16 MMA3 rows tile, stores its rounded rows and runs the
  `conv_window` body for its sixteen channels in the same launch
  (`cuda_core::dense_bf16_mma3_rows_gated_tail`). Gate, projection, round, tape copy, convolution, commit
  and add are one launch.
- `moe_tail` (both backends, grouped combine): the thread that combines a channel of the window's rows
  then runs the `conv_window` body for that channel (`moe_core::grouped_rows::combine_window`). Combine,
  tape copy, convolution, commit and add are one launch.
- `moe_plan` (CUDA, windows of 2 to 8 rows and at most 64 assignments): the CSR tables, the two
  permutations and the tile descriptors of the grouped route come from one launch
  (`moe_core::device_grouped::enqueue_sparse`) instead of the scratch clear, count, scan, scatter and
  materialize launches. The tables are integers and copied weights, the same words.
- `expert_prologue` (CUDA, BF16 operands, decode windows): the expert down projection computes its BF16
  activation pairs from the gate-up FP32 rows with the function of the activation launch
  (`cuda::core::mma::microscaled::launch_activated_down`, the decode-form tile), so the activation
  launch is gone. The row it activates is the one its descriptor's input addresses. The route weights
  stay in the combine: scaling the activation instead would change the down sums (that is the FAST
  lever below).
- `gather_gate_up` (CUDA, BF16 operands, decode windows): the expert gate-up projection reads the FP32
  token rows through the plan's assignment map and encodes them with the gather's function
  (`launch_gathered_gate_up`, the decode-form tile), so the gather launch is gone.
- `qkv_join` (CUDA, windows of 2 to 8 rows): every projection group of the attention prologue (six
  projections on a local visit, eight on a full one) is one grouped rows launch
  (`cuda_core::enqueue_bf16_dense_row_groups`) instead of one launch per group of four. Only on the
  dense routes whose own launches run that rows tile: the ordinary short projection and the rows
  planner of a packed verify window. The tensor route and a low-precision prompt plan keep their
  launches.
- `norm_join` (CUDA, windows of 2 to 8 rows, pass 0 without a readout): the layer-input RMSNorm is the
  row prologue of the joined projections' tile (`src/cuda/core/dense/bf16_rows_join.hpp`). Every CTA
  reduces each row with the norm kernel's own tree and the tile computes the values it would have
  loaded; one CTA per norm also stores the normalized rows.
- `controller_site` (CUDA, windows of 2 to 16 rows, pass 1 and 2): the q / k / v controllers share one
  down and one gate launch (`cuda_core::controller_block_down` / `_gate` over the site's streams), each
  on its own scratch slice.
- `controller_read` (CUDA, windows of 2 to 16 rows, pass 1 and 2): the down launch of a narrow controller
  computes the controller's bank readout itself and stores it for the gate launch
  (`cuda_core::controller_block_banks_admits`), so the readout launch is gone: two launches per
  controller, or two for the whole site.

The two expert stage forms use the decode-form tile, whose CTAs each recompute the prologue of their
rows, where the split chain may run another schedule. The visit cut does not force them. Each is taken
with `STRIX_EXPERT_PROLOGUE=1` / `STRIX_EXPERT_GATHER=1`, refused with `0`, and when unset only if both
of its costs are given and the fused stage is the cheaper one (`STRIX_EXPERT_PROLOGUE_SPLIT_US` and
`_FUSED_US`, `STRIX_EXPERT_GATHER_SPLIT_US` and `_FUSED_US`, microseconds from
`strix-visit-cut-cuda-fixture stagecost`). `strix-expert-stage-form/v1` reports each choice.

`STRIX_MOE_ROUTE_FOLD=1` (default off, FAST and TURBO only, never EXACT) is a separate lever on top of
`expert_prologue`: the route weight multiplies the expert activation before its BF16 store and the
combine adds the down rows without weights. It changes bits, so it needs the composite FAST gate v2
before any tier takes it by default; `strix-moe-route-fold/v1` reports the request.
- `read_norm` and `conv_add` (CUDA): the bank readout with the layer-input norm of a pass-0 site, and
  the lane post convolution with its residual add, each as one launch for any row count (the bodies
  of `STRIX_CUDA_DECODE_RESIDUAL_FUSION`).

A planned CUDA program consumes the cut through `CudaProgramRecipe::visit_cut` and
`apply_visit_cut`: a cut group with a fused body becomes one launch at its place, and a group without
one keeps its launches. A prefill chunk keeps its own fusions. Device identity and timing are pending.

<a id="persistent-visit"></a>
## Persistent visit kernel (CUDA)

`STRIX_PERSISTENT_VISIT=1` (default off) asks for one kernel per layer visit, with the cut groups as
phases separated by a grid barrier (`src/cuda/core/visit_barrier.cuh`). It is selected only when
`STRIX_PERSISTENT_VISIT_LAUNCH_US` and `STRIX_PERSISTENT_VISIT_BARRIER_US` hold the device's measured
costs and the launch is the dearer one; `strix-persistent-visit/v1` reports the choice. It never applies
on gfx1151. `strix-visit-cut-cuda-fixture cost` measures both numbers.

Body bound today: on a pass-0 visit that adds its residual, the `attention_tail` launch and the
MoE-site bank readout with its layer-input norm are two phases of one kernel
(`cuda_core::dense_bf16_mma3_rows_gated_tail_read_norm`): CTA r runs the read and norm of row r after
every CTA crossed the barrier. The barrier words clear themselves, so a captured graph replays the
kernel without a clearing node. The launch is refused, and the two launches stay, when the device
cannot hold the whole grid at once. Two barrier kernels of different streams must not run on one
device at the same time: the first backend to launch one owns them for the process until it is
destroyed (`visit_barrier::claim`), and any other stream keeps its two launches.

A second body uses the same barrier: on a pass-0 site with a readout, the bank readout with its
layer-input norm and the joined q / k / v projections are two phases of one kernel
(`read_norm_join`, `cuda_core::dense_mma3_rows_grouped_site`).

The barrier words carry the launch's epoch. A block counts itself with a compare-and-swap that restarts
the count whenever the word holds another launch's tag, so a launch never passes on what another launch
left there. Every eager launch has its own epoch. A captured launch keeps the epoch of its capture, and
the last block to pass clears the words for the next replay. After a failed stage, or an error the
runtime still reports at the start of a chunk, the backend also zeroes the words before the next
persistent launch. The other stages of a visit keep their own launches.

## Experimental shared attention and expert candidates

Each switch below defaults to `0`. Restart the process when changing a
switch. The candidates need native correctness and timing evidence before
automatic selection.

| Switch | Candidate | Admission |
| --- | --- | --- |
| `STRIX_DS41_CUDA_ATTN_FP16_RESIDUAL` | `ds41-attn-f16-query-residual-v1` (FAST) | CUDA DeepSeek FAST FP16 attention |
| `STRIX_DS41_HIP_ATTN_FP16_RESIDUAL` | `ds41-attn-f16-query-residual-v1` (FAST) | HIP DeepSeek FAST banded FP16 WMMA attention |
| `STRIX_DS41_CUDA_INDEX_BF16`, `STRIX_DS41_HIP_INDEX_BF16` | `ds41-index-bf16-tensor-v1` (FAST) | Eligible DeepSeek FAST prefill index rows with no candidate mask |
| `STRIX_ERNIE_HIP_INDEX_BF16` | `ernie-index-bf16-tensor-v1` (FAST) | ERNIE FAST HIP prefill with its normal head-admission mask. Governed by the ERNIE profile row `index_bf16` (`--index-bf16`): a provisional FAST / TURBO cell, `0` until its timing receipt is registered and always `0` under EXACT |
| `STRIX_CUDA_ENGRAM_BF16` | `engram-bf16-tensor-v1` (FAST) | CUDA DeepSeek FAST prefill with at least 16 Engram rows |
| `STRIX_CUDA_ENGRAM_PDL` | Ordered Engram lane-dot chain | CUDA PDL-capable image and the ordered projection route |
| `STRIX_CUDA_MOE_NATIVE_MXFP8` | `grouped-mxfp8-w8a8-f32-v1` (FAST) | Native CUDA image, FAST grouped MoE and at least 32 rows on an MXFP8 layer |
| `STRIX_CUDA_MOE_NVFP4_ROWS64` | 64-row W4A4 tile | Native CUDA W4A4 with an eligible row bound or mean and the incumbent tile request |
| `STRIX_EXPERT_MULTIROW_FIRST` | Copy priority for experts used by multiple live rows | Qwen CUDA tiered between-step promotion with a live route histogram |
| `STRIX_CPU_EXPERT_ATOMIC_DOORBELL` | Atomic generation wait in the expert pool | CPU routed expert executor |
| `STRIX_CPU_EXPERT_READ_AHEAD` | Bounded cache hints from recent expert misses | CUDA tiered host-expert service |

## Runtime controls and pack recipes awaiting integrated evidence

Defaults in this catalog refer to the revision in the availability column. Candidate bundles
describe controls that ship only with their implementation. Compare command line and HTTP with
the same model asset, tier and explicit settings. Restart the process for startup controls and
read the effective configuration or route receipt before comparing outputs. The pack build and
selection steps are in the [Qwen4 model guide](models/qwen4-35b-a3b.md).

### Qwen HIP prefill

| Lever | Control and comparison arm | Tier and default | Availability | Evidence |
| --- | --- | --- | --- | --- |
| <a id="qwen-prompt-grouped-moe"></a> **Grouped prompt MoE**. Groups the union of selected experts and keeps the ordered exact merge. The tiled route uses the bounded grouped workspace. | `STRIX_QWEN_PROMPT_GROUPED_MOE=0\|1`<br>`STRIX_QWEN_PROMPT_GROUPED_MOE=0`. | **EXACT, FAST, TURBO.** On for eligible tiled prompt routes since main. Explicit 0 restores the serial row loop and disables prompt MoE WMMA. | main | pending integrated run |
| <a id="qwen-prompt-moe-wmma"></a> **Prompt MoE FP16 WMMA**. Rounds routed expert operands for FP16 WMMA. EXACT and quality keep the grouped exact route. | `STRIX_QWEN_PROMPT_MOE_WMMA=1`<br>`STRIX_QWEN_PROMPT_MOE_WMMA=0`. | **FAST/TURBO candidate.** Off. Requires grouped MoE and admitted K-quant experts. | allin50 base | pending integrated run |
| <a id="qwen-capability-prompt-f16"></a> **Capability prompt FP16 program**. Binds eligible GDN input/output, QSA Q/K/V/output and shared-expert projection families to FP16 WMMA with a separate numerical identity. It handles full 32-row groups and leaves small remainders to the exact forms. | `STRIX_QWEN_CAPABILITY_PROMPT_F16=0\|1`<br>`STRIX_QWEN_CAPABILITY_PROMPT_F16=0`. | **TURBO, explicit FAST candidate.** Off on the allin50 base. The later program defaults on in TURBO for eligible shapes. FAST needs explicit 1. EXACT and quality decline it. | later integration | pending integrated run |
| <a id="qwen-qsa-prefill-score-group"></a> **QSA prefill score grouping**. Reads selected key rows once per group. On the grouped prefill path, both score and output groups must be admitted. | `STRIX_QSA_PREFILL_GROUP=N`<br>`STRIX_QSA_PREFILL_GROUP=0`. | **EXACT, FAST, TURBO.** Unset selects the largest compiled divisor of query heads per KV head, eight on Qwen4. The score group must divide that head count. | allin50 base | pending integrated run |
| <a id="qwen-qsa-prefill-output-group"></a> **QSA prefill output grouping**. Shares value rows across a group. Use an admitted divisor of the query-head count per KV head. | `STRIX_QSA_PREFILL_OUT_GROUP=N`<br>`STRIX_QSA_PREFILL_OUT_GROUP=0`. | **EXACT, FAST, TURBO.** Unset selects the largest compiled divisor of query heads per KV head, eight on Qwen4. | allin50 base | pending integrated run |
| <a id="qwen-qsa-prefill-slots"></a> **QSA prefill score slots**. Sets the number of selected key slots assigned per wave. | `STRIX_QSA_PREFILL_SLOTS=4\|8\|16`<br>`STRIX_QSA_PREFILL_SLOTS=16`. | **EXACT schedule.** 16 for grouped prefill. | main | pending integrated run |
| <a id="qwen-gdn-prefill-q8-rows"></a> **GDN all-Q8 known-prefill rows**. Admits the wide T-row entry when the required GDN inputs use Q8 storage. The optional BF16 workspace has its own switch. | `STRIX_PREFILL_GDN_Q8_ROWS=1`<br>`STRIX_PREFILL_GDN_Q8_ROWS=0`. | **EXACT schedule, also available in FAST/TURBO.** Off. | allin50 base | pending integrated run |
| <a id="qwen-prompt-hc-shape"></a> **Prompt hyper-connection WMMA geometry**. Admits the Qwen4 prompt-only shape to shared WMMA HC projections. Requires eligible Q8_0 down/up, FP32 normalized rows and the WMMA output form. | `STRIX_HC_WIDE=0\|1`<br>`STRIX_HC_WIDE=0`. | **FAST/TURBO prompt WMMA schedule.** Inherits the prompt arithmetic and HC form selectors. The eligible prompt-only Qwen4 geometry can run the wide form. | later integration | pending integrated run |
| <a id="qwen-prompt-ple-bf16-rows"></a> **Batched BF16 PLE projections**. Batches the two typed wave projections while preserving the ordered per-row reduction. | `Automatic on eligible BF16 key/value rows`<br>Automatic per-row fallback for other shapes. | **EXACT schedule.** On when both BF16 projections and the row shape qualify. | later integration | pending integrated run |
| <a id="qwen-teacher-prompt-route"></a> **Teacher-forced served prompt scoring**. Scores the shared automatic prompt route. Native reference mode captures the reference and null on the same pack and can match the serving context. | `--teacher-forced-score=prompt` / `gate_capture.py --prompt-route` / `--native-reference` / `--null LAYER[:SEED]` / `--context N`<br>Omit the prompt-route and native-reference options. | **Qualification tooling.** Explicit. The unqualified scoring command uses its existing route. | allin50 base | pending integrated run |
| <a id="qwen-prompt-moe-receipt"></a> **Prompt MoE WMMA route witness**. Requires evidence that the measured prompt route used the requested MoE implementation. Needs the spool tail, manifest and both free-running route arms. | `gate_v2.py qual --require-prompt-moe-wmma`<br>Omit `--require-prompt-moe-wmma`. | **Qualification tooling.** Off. | allin50 base | pending integrated run |
| <a id="qwen-prompt-hc-wmma-output"></a> **Prompt HC WMMA output form**. Selects the 16-row WMMA output for eligible prompt-only HC geometry with compatible normalization and workspace. | `STRIX_HCW_OUTPUT=2`<br>`STRIX_HCW_OUTPUT=1`. | **FAST/TURBO prompt WMMA schedule.** Mode 1 remains the switch default. The FP16 prefill program can select the output form independently. | later integration | pending integrated run |
| <a id="qwen-qsa-window-out-group"></a> **QSA verify value/output grouping**. Shares value rows across heads where that geometry is compiled. The table selects a group and feature split by verify width. | `STRIX_QSA_WINDOW_OUT_GROUP=0\|2\|3\|4\|6\|12` / `STRIX_QSA_WINDOW_OUT_TABLE=0\|1`<br>`STRIX_QSA_WINDOW_OUT_GROUP=0`. | **EXACT schedule.** Eligible QPF2K defaults select group 4 with the per-window table. Baseline disables the grouped route. | main | pending integrated run |

### Qwen HIP decode and MTP

| Lever | Control and comparison arm | Tier and default | Availability | Evidence |
| --- | --- | --- | --- | --- |
| <a id="qwen-mtp-prefix-vocab"></a> **MTP draft vocabulary prefix**. The Qwen4 draft head covers 98,304 leading IDs, the 33 control IDs in [248044, 248077), and a bounded context selection. The target still verifies proposals with its full vocabulary. | `--mtp-draft-vocab prefix:N,controls:A-B`<br>Use an explicit draft vocabulary instead. | **TURBO Qwen4 candidate, drafter only.** The Qwen4 TURBO target profile selects the prefix when supported. Other profiles and explicit vocabulary choices retain their existing selection. | candidate bundle | pending integrated run |
| <a id="qwen-mtp-profile-depth"></a> **MTP profile draft depth**. Overrides the target profile's draft depth. Adaptive restores the multi-row 2/4/8 verify set needed for the cohort route. | `STRIX_MTP_PROFILE_DRAFT_DEPTH=1..7\|adaptive`<br>Unset `STRIX_MTP_PROFILE_DRAFT_DEPTH`. | **TURBO Qwen4 target profile.** Unset keeps the bundle's adaptive depth and 2/4/8-row verify windows (Qwen4 since same-build C1 depth ABBA); =1 restores the depth-1 cap. | candidate bundle | pending integrated run |
| <a id="qwen-mtp-fixed-depth"></a> **MTP fixed-depth draft submission**. A fixed depth can submit consecutive drafts with device feedback before the host reads their results. Verify and capacity still bound the round. | `STRIX_MTP_DEPTH_POLICY=adaptive\|fixed:1 through fixed:8`<br>`STRIX_MTP_DEPTH_POLICY=adaptive`. | **Greedy MTP scheduling.** Adaptive. | candidate bundle | pending integrated run |
| <a id="qwen-hc-splitk-decode"></a> **Split-K hyper-connection decode**. Splits the Q8-input HC projection work over the width. The changed reduction has its own numerical identity. | `STRIX_HC_SPLITK_DECODE=0\|1`<br>`STRIX_HC_SPLITK_DECODE=0`. | **TURBO Qwen4 candidate.** On in the Qwen4 port where its TURBO decode capability admits the geometry. FAST and EXACT keep their existing arithmetic. | candidate bundle | pending integrated run |
| <a id="qwen-decode-f32-residual"></a> **FP32 decode residual streams**. Stores HC residual streams and MoE router input in FP32 on the admitted eager serial route. | `STRIX_QWEN_DECODE_F32_RESIDUAL=1`<br>`STRIX_QWEN_DECODE_F32_RESIDUAL=0`. | **FAST/TURBO candidate.** Off. EXACT and quality refuse it. Window and serving paths are outside its admitted scope. | later integration | pending integrated run |
| <a id="qwen-decode-moe-dot2"></a> **Serial MoE BF16 dot2**. Uses the shared BF16 dot2 policy in routed expert projections. | `STRIX_MOE_DECODE_DOT2=1`<br>`STRIX_MOE_DECODE_DOT2=0`. | **FAST/TURBO candidate.** Off. Requires gfx1151 serial wave-row decode without MTP. | allin50 base | pending integrated run |
| <a id="qwen-decode-router-shared-gate"></a> **Router shared-expert gate row**. Adds the shared expert's scalar gate as a row in the staged router for eligible Qwen4 single-row decode. EXACT keeps the separate scalar. | `STRIX_ROUTER_SHARED_GATE=1`<br>`STRIX_ROUTER_SHARED_GATE=0`. | **FAST/TURBO candidate.** Off. | candidate bundle | pending integrated run |
| <a id="qwen-decode-staged-router"></a> **Staged router for the Qwen4 geometry**. Uses descriptor-sized staged router members for eager and eligible MTP windows. Existing launch-shape admission still applies. | `STRIX_ROUTER_STAGED_STEPS16=0\|1`<br>`STRIX_ROUTER_STAGED_STEPS16=0`. | **EXACT schedule.** The descriptor-controlled staged form is admitted on Qwen4. Explicit 0 keeps its parallel one-row form. | allin50 base | pending integrated run |
| <a id="qwen-qsa-decode-split-k"></a> **One-row QSA split-K**. Changes the order of the indexed-attention reduction with FP32 weights on eligible gfx1151 eager single-row decode. | `STRIX_QSA_DECODE_SPLIT_K=1`<br>`STRIX_QSA_DECODE_SPLIT_K=0`. | **FAST/TURBO candidate.** Off. HTTP needs the single runner selected by --http-batch 0. | candidate bundle | pending integrated run |
| <a id="qwen-decode-ple-fused"></a> **One-row fused PLE decode**. Shares the value normalization with the PLE gate epilogue for eligible one-row decode, combining four launches into two. | `STRIX_DECODE_PLE_FUSED=1`<br>`STRIX_DECODE_PLE_FUSED=0`. | **EXACT schedule.** Off. | candidate bundle | pending integrated run |
| <a id="qwen-hip-completion-spin"></a> **Bounded HIP completion polling**. Polls submitted completion for the selected microsecond budget and falls back to the native wait. Synchronization still protects the readback. | `STRIX_HIP_COMPLETION_SPIN_US=0..1000`<br>`STRIX_HIP_COMPLETION_SPIN_US=0`. | **EXACT schedule.** 0 keeps the blocking wait. | candidate bundle | pending integrated run |
| <a id="qwen-hip-prefill-csr-arena"></a> **Lazy HIP prefill CSR arena**. Allocates the full compiled A8 CSR arena at first use outside graph capture. Full and partial prefill pieces reuse the allocation in stream order. | `STRIX_HIP_PREFILL_CSR_ARENA=1`<br>`STRIX_HIP_PREFILL_CSR_ARENA=0`. | **EXACT schedule.** Off. | candidate bundle | pending integrated run |
| <a id="qwen-ple-timing"></a> **Host PLE timing breakdown**. Extends the existing timing switch with online and background hash/gather spans and their join time. | `STRIX_PREFILL_TIMING=1`<br>`STRIX_PREFILL_TIMING=0`. | **Diagnostic, all tiers.** Off. | candidate bundle | pending integrated run |

### Shared prefill

| Lever | Control and comparison arm | Tier and default | Availability | Evidence |
| --- | --- | --- | --- | --- |
| <a id="hy4-moe-route-bf16"></a> **Hy4 BF16 routed MoE slots**. Uses the shared BF16 storage policy for routed expert output slots during prefill. | `STRIX_HY4_MOE_ROUTE_BF16=1`<br>`STRIX_HY4_MOE_ROUTE_BF16=0`. | **FAST candidate.** Off in the qualified preset. This candidate requires explicit or provisional admission in FAST/TURBO. | allin50 base | pending integrated run |

### Strix serving and speculation

| Lever | Control and comparison arm | Tier and default | Availability | Evidence |
| --- | --- | --- | --- | --- |
| <a id="hip-spec-tail-depth"></a> **Measured fixed-depth tail rounds**. Chooses a uniform depth from per-lane acceptance and measured round prices after lanes finish. Sampled rounds, full rounds and rounds without a useful price keep the fixed depth. STRIX_SERVE_RECEIPT=1 reports the tail rounds. | `STRIX_SERVE_TAIL_DEPTH=0\|1`<br>`STRIX_SERVE_TAIL_DEPTH=0`. | **FAST/TURBO served scheduling.** On in the later tail scheduler when an eligible fixed-depth greedy round is underfilled. | later integration | pending integrated run |
| <a id="prepared-gqa-multirow-prologue"></a> **Prepared GQA multi-row prologue**. Combines the post-projection clip, relative term, KV convolution and RMS work. HIP keeps cache append in the attention stage. The receipt reports the backend and source of the choice. | `STRIX_SERVE_PREPARED_GQA_PROLOGUE=0\|1`<br>`STRIX_SERVE_PREPARED_GQA_PROLOGUE=0`. | **EXACT schedule, inherited.** CUDA and explicit HIP turbo-wide already enabled it. The HIP extension enables it by default for admitted prepared GQA visits. | later integration | pending integrated run |
| <a id="hip-verify-step-lanes"></a> **Grouped HIP attention verify step**. Packs the step-lane launch for an entire verify round while preserving score and output ownership. | `Automatic for admitted WMMA verify windows`<br>Automatic row-mode fallback. | **EXACT schedule.** On for eligible verify shapes. Row-mode paths keep their existing plans. | allin50 base | pending integrated run |
| <a id="hip-bf16-verify-fine-buckets"></a> **Fine HIP BF16 verify buckets**. Uses the smallest covering row bucket. The off arm restores the larger launch bucket. | `STRIX_HIP_BF16_VERIFY_FINE_BUCKETS=0\|1`<br>`STRIX_HIP_BF16_VERIFY_FINE_BUCKETS=0`. | **EXACT schedule.** On for supported HIP BF16 verify projections. | allin50 base | pending integrated run |
| <a id="hip-sp4-verify-head-wide"></a> **Wide SP4 verify head**. Reads the SP4 head once per wide verify pass using a 32-row or 64-row tile where admitted. | `STRIX_HIP_SP4_HEAD_WIDE=0\|1`<br>`STRIX_HIP_SP4_HEAD_WIDE=0`. | **EXACT schedule within the selected SP4 identity.** On for eligible gfx1151 SP4 head forms. | later integration | pending integrated run |
| <a id="hip-grouped-moe-fp16-weighting"></a> **Grouped FP16 MoE weighting mode**. Mode 1 folds router weights before down. Mode 2 applies router weighting after down. Both use the shared grouped FP16 projections. | `STRIX_HIP_MOE_FP16=0\|1\|2`<br>`STRIX_HIP_MOE_FP16=1` restores the preset weighting mode. Use 0 to disable the FP16 form. | **TURBO.** The HIP turbo-wide preset binds 1. Explicit 2 selects the alternate arithmetic. | allin50 base | pending integrated run |
| <a id="hip-moe-router-ksplit"></a> **HIP MoE K-split router**. Splits the router dot product over waves. The verify calibration remeasures a contradictory curve before it is used or cached. | `STRIX_HIP_MOE_ROUTE_KSPLIT=0\|1`<br>`STRIX_HIP_MOE_ROUTE_KSPLIT=0`. | **TURBO.** The HIP turbo-wide preset binds 0: it runs only on fused-router visits of at most 8 rows, with no measured cost effect there, and it changes router weight bits. Explicit 1 selects it. Outside that preset the normal resolver applies. | later integration | pending integrated run |
| <a id="hip-turbo-wide-plain-sp4"></a> **SP4 gate on plain HIP turbo-wide decode**. Selects the calibrated low-bit image by tensor role. Explicit member settings are honored and the asset and band guards still apply. | `STRIX_INK_LOWBIT_HEAD=sp4t-attn-gate` / `STRIX_INK_W6_TILED_ATTENTION=0` / `STRIX_INK_W6_REGISTER_B=0`<br>Use `STRIX_SERVE_PRESET` unset or override the preset members for an A/B. | **TURBO preset.** Plain HIP turbo-wide binds the SP4 attention, gate and head. Speculative turbo-wide uses W6 attention and the SP4 head. | later integration | pending integrated run |
| <a id="adaptive-draft-policy"></a> **Adaptive model drafter**. Uses request context to choose the model drafter and caps adaptive depth from observed acceptance. A forced fixed depth keeps its grant. | `STRIX_SPEC_ADAPTIVE_DRAFT=auto\|off`<br>`STRIX_SPEC_ADAPTIVE_DRAFT=off`. | **FAST/TURBO.** Auto for the eligible Inkling FAST/TURBO binding. EXACT keeps its existing policy. | allin50 base | pending integrated run |
| <a id="adaptive-draft-measured-arms"></a> **Measured lookup and plain arms**. The context rule selects between model drafters. The measured selector still probes and can choose lookup or plain decode. | `STRIX_SPEC_ADAPTIVE_DRAFT_MEASURED=0\|1`<br>`STRIX_SPEC_ADAPTIVE_DRAFT_MEASURED=0`. | **FAST/TURBO.** On when adaptive draft selection is in use. | allin50 base | pending integrated run |
| <a id="draft-selector-w6-tiled"></a> **Tiled W6 draft selector**. Projects draft candidates through the N16 tiled selector. Target verification still determines committed tokens. | `STRIX_DRAFT_SELECTOR_W6_TILED=1`<br>`STRIX_DRAFT_SELECTOR_W6_TILED=0`. | **TURBO, drafter only.** Off unless requested by configuration. Requires an admitted W6 selector image. | allin50 base | pending integrated run |
| <a id="serve-pack-prompt-chunks"></a> **Packed cold prompt pieces**. Runs independent cold prompt pieces inside one admitted packed prefill pass. Each piece keeps its own state and publish boundary. | `STRIX_SERVE_PACK_PROMPT_CHUNKS=0\|1`<br>`STRIX_SERVE_PACK_PROMPT_CHUNKS=0`. | **EXACT schedule where the backend certifies the same pieces.** The shared fallback is off. Eligible owners can supply a default and an explicit value wins. | allin50 base | pending integrated run |
| <a id="serve-co-forward-shared"></a> **Shared mixed prefill and decode scheduling**. Where bound, admits prompt work under a decode turn's step budget. Mixed-forward stage dispatch without an admitting backend does not activate a new route. | `STRIX_SERVE_CO_FORWARD=1`<br>`STRIX_SERVE_CO_FORWARD=0`. | **FAST/TURBO candidate.** Off for the shared switch. | allin50 base | pending integrated run |
| <a id="hip-w6-verify-projection"></a> **Wide W6 register-B verify projection**. Streams one W6 weight image per eligible 49–64-row projection using a 64-row tile. | `STRIX_INK_W6_REGISTER_B=0\|1` / `STRIX_INK_W6_TILED_ATTENTION=0\|1`<br>`STRIX_INK_W6_REGISTER_B=0`. | **TURBO preset, exact schedule within the W6 identity.** Uses the wide tile when an admitted W6 register-B image is bound. HIP turbo-wide binds the W6 forms for speculation. | later integration | pending integrated run |

### RTX serving and decode

| Lever | Control and comparison arm | Tier and default | Availability | Evidence |
| --- | --- | --- | --- | --- |
| <a id="cuda-turbo-wide-decode-program"></a> **CUDA TURBO wide decode program**. Combines those switches with wide's paged KV, wide mixed graphs, INT8 head and drafter, E4M3 attention and block-scaled MoE. Backend KV admission can select paged BF16. | `--profile turbo + STRIX_SERVE_PRESET=wide`<br>Unset `STRIX_SERVE_PRESET`. | **TURBO program.** The preset is explicit. On CUDA its TURBO column binds the fixed-depth band, packed row split and W8A8 band. Explicit member values win. | later integration | pending integrated run |
| <a id="cuda-served-fixed-depth-band"></a> **Served fixed-depth row band**. A band of 512 offers depth 7 up to 64 lanes when a round fits, bypassing adaptive acceptance trim. The value 1 forces the fixed schedule at any admitted width and keeps the trim. | `STRIX_SERVE_FIXED_DEPTH=0\|1\|N`<br>`STRIX_SERVE_FIXED_DEPTH=0`. | **FAST/TURBO scheduling.** Uses the engine's configured band when unset. CUDA TURBO wide binds 512 rows. | later integration | pending integrated run |
| <a id="cuda-packed-verify-row-split"></a> **Packed CUDA verify-row split**. Packs a request's verify rows so each KV tile is read once per request, head and shard. Eligible paged and contiguous KV use the shared row split. | `STRIX_CUDA_DECODE_LANE_ROWS8=0\|1`<br>`STRIX_CUDA_DECODE_LANE_ROWS8=0`. | **TURBO preset member, exact schedule within the chosen KV arithmetic.** CUDA TURBO wide sets 1. Otherwise the route's existing admission applies. | later integration | pending integrated run |
| <a id="cuda-compact-row-split-grid"></a> **Compact CUDA row-split grid**. Launches only populated query tiles and shards. Explicit 1 forces the compact grid and 0 forces the row grid. | `STRIX_CUDA_ROW_SPLIT_COMPACT=0\|1`<br>`STRIX_CUDA_ROW_SPLIT_COMPACT=0`. | **EXACT schedule.** Unset compacts packed launches and keeps the row grid otherwise. | later integration | pending integrated run |
| <a id="cuda-bf16-row-split-pipeline"></a> **CUDA BF16 row-split K/V pipeline**. Overlaps K/V copies with the current tile's arithmetic. Keeps the split ranks, tile traversal, relative bias, sinks and merge order. | `STRIX_CUDA_ROW_SPLIT_PIPELINE=0\|1`<br>`STRIX_CUDA_ROW_SPLIT_PIPELINE=0`. | **EXACT schedule.** On for compact packed paged BF16 row-split launches when the device admits the larger shared-memory layout. Taken only while its grid launches as many CTAs as the one-stage layout (`RowSplitWork::deeper_fills`, from the device residency of both kernels); a residency-bound wide round keeps the one-stage layout. | later integration | pending device identity and timing |
| <a id="cuda-w8a8-row-band"></a> **W8A8 attention and head row band**. Uses per-row quantized activations for more than 16 rows of the E4M3 attention projections and INT8 head. Narrow rows keep their admitted forms. | `STRIX_INK_TENSOR_W8A8=band`<br>`STRIX_INK_TENSOR_W8A8=1` restores the earlier W8A8 policy, or 0 disables W8A8. | **TURBO.** CUDA TURBO wide binds band. Outside that preset use the resolved row-weight policy. | later integration | pending integrated run |
| <a id="cuda-draft-w8a8-row-band"></a> **W8A8 drafter row band**. Projects wide drafter rows as one chunk with the shared W8A8 body. Target verification still decides acceptance. | `STRIX_DRAFT_W8A8_BAND=0\|1`<br>`STRIX_DRAFT_W8A8_BAND=0`. | **TURBO, drafter only.** On where the target advertises this CUDA band. | later integration | pending integrated run |
| <a id="cuda-controller-site"></a> **CUDA controller site launch**. Batches each Q/K/V controller leaf over controller sites in a single launch. Each controller keeps its FP32 arithmetic and its scratch region. | `--latency-forms=site` / `--latency-forms=site-off`<br>`--latency-forms=site-off`. | **EXACT schedule.** On when the incumbent CUDA latency program admits controller and residual bank batching. Both spellings select a comparison arm. | allin50 base | pending integrated run |
| <a id="cuda-router-split-rows"></a> **CUDA few-output router row split**. Splits the dense FP32 output launch by input row. The off arm restores the short-row bucket. | `STRIX_CUDA_ROUTER_ROWS_SPLIT=0\|1`<br>`STRIX_CUDA_ROUTER_ROWS_SPLIT=0`. | **EXACT schedule.** On for the admitted multi-row 128-expert router. | allin50 base | pending integrated run |
| <a id="cuda-paired-dense-mma"></a> **Paired CUDA dense output tiles**. Pairs output tiles to reuse the activation in a CTA. Narrow output grids keep the single-tile form. | `Automatic on admitted wide BF16 groups`<br>Automatic single-tile fallback for narrow grids. | **EXACT schedule.** On above one resident wave of the single-tile kernel. | allin50 base | pending integrated run |
| <a id="cuda-int8-head-producer"></a> **INT8 head producer**. Uses the updated shared INT8 row-weight producer where admitted, keeping the head's numerical identity. | `STRIX_INK_TENSOR_HEAD=0\|1`<br>`STRIX_INK_TENSOR_HEAD=0`. | **FAST/TURBO INT8 head.** Follows the existing head selection. The CUDA wide preset binds 1. | later integration | pending integrated run |
| <a id="cuda-block-scaled-moe"></a> **Block-scaled CUDA MoE program**. Uses the NVFP4/MXFP8 block-scaled image and a shared single-launch prologue for small-M expert descriptors, mapping and token quantization. | `STRIX_INK_MOE_BLOCK_SCALED_DECODE=0\|1` / `STRIX_MOE_EXPERT_GEMM=table\|w4a4\|incumbent`<br>`STRIX_INK_MOE_BLOCK_SCALED_DECODE=0` or `STRIX_MOE_EXPERT_GEMM=incumbent` for the small-M form. | **FAST/TURBO preset.** CUDA wide enables the image. FAST wide selects w4a4, and TURBO wide selects table. | later integration | pending integrated run |
| <a id="hip-prefill-moe-wide"></a> **HIP FP16 wide prefill MoE**. Uses 128-row descriptors for admitted FP16 prefill passes of 256 rows or more. | `STRIX_HIP_PREFILL_MOE_WIDE=1` with `STRIX_HIP_MOE_FP16=1` | **HIP TURBO explicit.** Defaults to the incumbent FP16 schedule. | shared profile resolver | pending integrated model gate |
| <a id="cuda-turbo-wide-round-pipeline"></a> **CUDA TURBO wide round pipeline**. Overlaps the successor draft with fixed-depth verify and defers the prior reply. Moves the verify K/V store into the fused prologue and enables its programmatic launch edge. | `STRIX_SERVE_PRESET=wide` under `--profile turbo` on CUDA (unset `STRIX_SERVE_TURBO_WIDE_PIPELINE`) | **CUDA TURBO wide default** (receipt `[serve-turbo-wide-pipeline] 1(tier-default)`). `STRIX_SERVE_TURBO_WIDE_PIPELINE=0` restores the wide schedule without it; each member turns off individually through `STRIX_SERVE_ROUND_CHAIN=0`, `STRIX_SPEC_LAGGED_COMMIT=0`, `STRIX_SERVE_PREPARED_GQA_WINDOW_APPEND=0` and `STRIX_SERVE_PREPARED_GQA_PROLOGUE_PDL=0`. FAST, EXACT and HIP never bind it. | host preset parity | RTX PRO ABBA, CUDA TURBO wide: C64 +3.9 %, C1 and C8 tie; integrated device re-check pending |
| <a id="cuda-wide-native-moe-tile"></a> **Wide native CUDA MoE tiles**. Uses the existing two-panel native NVFP4 projection schedule for the shared grouped decode and verify path at 64–512 physical rows. The expert descriptors and ascending K-block accumulation order are preserved. | `STRIX_CUDA_MOE_WIDE_NATIVE_TILE=1` | **FAST/TURBO candidate** on the block-scaled NVFP4 route. Default off pending device qualification. | build and host qualification | pending device run |
| **CUDA wide GQA projection batches**. The resident row-band schedule batches Q, K, V, relative, sink and output-gate projections with the same CTA height, with a separate activation image for each distinct input. The original FP8 quantizer, K chain and per-projection output extent are preserved. `STRIX_CUDA_GQA_PROJECTION_TRACE=1` reports batch admission and declines. | `STRIX_CUDA_GQA_WIDE_PROJECTION_BATCH=1` | **TURBO candidate** with resident E4M3 attention and W8A8 `band`. Default off pending device qualification. | build and host qualification | pending device run |
| <a id="cuda-block-scaled-moe-fused"></a> **Fused CUDA MoE projection tails**. Fuses gate/up with SwiGLU and activation quantization, then pairs down projection with ordered combination in admitted NVFP4/MXFP8 decode and verify up to 64 rows. | `STRIX_MOE_EXPERT_GEMM=fused`<br>w4a4 fixes the split body. | **TURBO preset.** The TURBO table selects fused for a one-tile launch and split for wider admitted launches. | candidate bundle | pending integrated run |

### Qwen4 weight packs

| Lever | Control and comparison arm | Tier and default | Availability | Evidence |
| --- | --- | --- | --- | --- |
| <a id="qwen4-g5-pack"></a> **Qwen4 G5 TURBO pack**. Admits qwen4-udplus-g5-q5ple-v1 by tensor types before drafter discovery. Routed gate/up use Q5_K throughout. The supplied profile file must match the declared pack. | `--profile turbo` / `--turbo-profile-model` / `--turbo-profile-model-pack`<br>Pass an explicit `--turbo-weights`, `--turbo-weight-bits`, `--turbo-weights-pack` or `--turbo-weights-profile-pack`. | **TURBO.** The Qwen4 HIP launcher preset looks for qwen4fix4-g5.gguf beside the supplied asset. A missing file keeps the supplied asset and prints a note. | allin50 base | pending integrated run |
| <a id="qwen4-udplus-pack"></a> **Qwen4 UD+5 comparison pack**. The format keeps Q4_K routed gate/up in blocks 0–23. Admission uses tensor types. | `Supply a GGUF admitted as qwen4-udplus-q5ple-v1`<br>Supply the Q8_0 pack. | **TURBO-class comparison pack, unqualified.** Explicit asset. An explicit weight selection bypasses G5 substitution under the HIP launcher preset. | allin50 base | pending integrated run |
| <a id="qwen4-g5-conversion"></a> **Qwen4 G5 conversion recipe**. Quantizes earlier routed gate/up from BF16 and copies later gate/up and all down from the checked source pack. | `--recipe tools/qwen4/recipes/g5.json --recipe-source GGUF` / `or --expert-raise gate_up:q5_k@0-23 with --reuse GGUF`<br>Omit `--recipe` or `--expert-raise` when building the incumbent pack. | **TURBO pack tooling.** Explicit build option. The G5 recipe is available with the recipe-capable converter. | allin50 plus recipe candidate | pending integrated run |
| <a id="qwen4-q8hc-recipe"></a> **Qwen4 Q8HC quality recipe**. Creates qwen4-strix-q8hc-v1 with Q8_0 dense weights, experts, indexer and PLE, BF16 HC mixers, and F32 auxiliaries. | `--recipe tools/qwen4/recipes/q8hc.json`<br>Choose the existing pack instead. | **FAST quality candidate.** Explicit converter recipe and explicit asset selection. | candidate bundle | pending integrated run |
| <a id="qwen4-ple-table-storage"></a> **Qwen4 Q8_0 PLE table**. Stores the PLE n-gram lookup table in Q8_0. Repack stores the table from BF16 values, those of the pack or of `--ple-source`, a file of the same checkpoint, and keeps the remaining tensors. Tensor types admit the G5 and UD+5 packs with this table as qwen4-udplus-g5-q8ple-v1 and qwen4-udplus-q8ple-v1. | `--ple-type q8_0` / `--repack-ple PACK [--ple-source BF16_FILE]`<br>Omit the PLE table override. | **Pack construction and qualification.** Explicit pack construction. Legacy pack formats stay selected by their pack recipe. | candidate bundle | pending integrated run |
| <a id="qwen4-ple-projection-storage"></a> **Qwen4 Q8_0 PLE projections**. Stores the PLE key and value projection weights as Q8_0 on an opt-in TURBO candidate. The PLE table has its own setting. | `--ple-proj-q8`<br>Omit `--ple-proj-q`8. | **Pack construction and qualification.** Off. The legacy Q8_0 and Q4_K packs use BF16 PLE projections by default. | candidate bundle | pending integrated run |
| <a id="qwen4-dense-bf16-storage"></a> **Qwen4 dense BF16 weights**. Keeps eligible dense matrices in BF16 while the routed experts keep the selected quantized types. | `--dense-bf16`<br>Omit `--dense-bf`16. | **Pack construction and qualification.** Off on legacy packs that otherwise quantize the dense weights. | candidate bundle | pending integrated run |
| <a id="qwen4-expert-storage-overrides"></a> **Qwen4 expert role overrides**. Quantizes routed gate/up or down from the release as Q5_K, Q6_K or Q8_0 in the selected blocks. The converter rejects overlapping overrides. | `--expert-raise ROLE:TYPE[@LO-HI]`<br>Omit `--expert-raise`. | **Pack construction and qualification.** Explicit. Omitted roles and blocks follow the selected pack and source. | allin50 base | pending integrated run |
| <a id="qwen4-h32-pack"></a> **Qwen4 H32 IQ4_NL candidate pack**. Uses signed 32-value Hadamard blocks with IQ4_NL for every routed expert role. The runtime validates the common basis and pack before execution. | `--pack h32_iq4_nl` / `explicit asset with --profile turbo`<br>Supply the incumbent pack. | **TURBO HIP candidate.** Explicit. G5 remains the launcher preset file. | candidate bundle | pending integrated run |

### Qualification

| Lever | Control and comparison arm | Tier and default | Availability | Evidence |
| --- | --- | --- | --- | --- |
| <a id="gate-v2-class-rule"></a> **Gate v2 FAST class rule**. Uses class and total evidence and a per-window catastrophe guard. See the [gate methodology](methodology.md#tiers-and-gate-v2). | `gate_v2.py qual, default FAST` / `--tier turbo selects the window rule`<br>Select `--tier` turbo for TURBO qualification only. | **FAST qualification.** Class and pooled-total verdicts in the later gate revision. | later integration | pending integrated run |

### MiniMax decode wire BF16

`STRIX_MM_DECODE_WIRE_BF16` selects `minimax-decode-xjoin-bf16-rne-v1`
for decode half-sums, including C1, DSpark verify windows and C8 cohorts.
FAST class: ON by default under `--profile fast` and `--profile turbo`
(also the implicit FAST preset when no `--profile` is given). `--profile exact`,
`--baseline`, `STRIX_MM_BASELINE=1` and `STRIX_BASELINE=1` keep the FP32 join;
an explicit `=1` is refused there. `STRIX_MM_DECODE_WIRE_BF16=0` restores the
incumbent FP32 path in every tier. Restart both ranks with matching settings
and an active decode exchanger; the rank agreement refuses a mismatched pair.
It binds the shared pair exchange adapter (`PackedPairJoin`): the shared
BF16 RNE packer halves payload bytes and both ranks sum both rounded operands
in rank order. The exchange-boundary schedule keeps its in-kernel RX wait,
weight warming and loads-first post kernel. The pack kernel replaces the FP32
in-place producer and split frame. The invalid-value counter is host-coherent,
with no per-step reset or readback. Only steps without a head exchange its
verdict. Prefill wire policy is independent.

Quality (FAST, `gate_v2.py qual`, 2x gfx1151, EXL3 3.06 bpw, four held-out
windows, K=256 decode dump = 1,020 scored rows, MoE layer-3 one-ulp nulls x3):

| Arm | KL | top-1 | dNLL | Route flip ratio | Verdict |
| --- | --- | --- | --- | --- | --- |
| Replay (routes of the reference) | 0.00420 | 0.9971 (null 0.9938) | -0.00351 (se 0.00380; null +0.00500) | 0.21 | PASS FAST and TURBO |
| Free-running | 0.42181 (null 0.67666) | 0.8324 (null 0.7863) | -0.09583 (null +0.04284) | - | PASS under the null floor |

Throughput (FAST, 2x gfx1151, EXL3 3.06 bpw, HTTP serve `--profile fast`,
interleaved ABAB, FP32 wire vs BF16 wire):

| Workload | FP32 wire | BF16 wire | Change |
| --- | --- | --- | --- |
| C1 prose, 128 tokens end to end | 17.16 tok/s | 19.73 tok/s | +15.0 % |
| C8 concurrent, 8 x 128 tokens | 46.94 tok/s | 48.48 tok/s | +3.3 % |

The profile resolver admits the FAST cell through a startup-scope ladder row
(`kDecodeWireStartupLadder`: backend `hip`, device `gfx1151`, decode, x1.15,
noise 0.01): the join format is fixed when the exchanger is built, so the row
holds no context band or execution key. TURBO nests the FAST cell. The MiniMax
pair adapter resolves on the measured pair scope (HIP, gfx1151).
