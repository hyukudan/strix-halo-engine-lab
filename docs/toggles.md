# Toggles

[Español](toggles.es.md)

This page lists the user-visible switches: CLI flags, `STRIX_*` environment variables and CMake options.
It says what each one does, what the default is, and when other hardware would want a different value.
It does not repeat measured gains. Gains, preconditions and receipts live in
[optimizations.md](optimizations.md) and the machine-readable [optimizations.json](optimizations.json).
Per-model numbers live in [performance.md](performance.md) and [measured-gains.md](measured-gains.md).

The defaults are tuned for one target: gfx1151 (Ryzen AI Max+ 395) with 128 GB of unified memory,
and a pair of these over USB4. On that target the plain command already runs the measured production path.
You only need this page to inspect a path, to debug, or to move the engine to different hardware.

## Rules that apply to every toggle

- An argument on the command line wins over a default. A variable already set in the environment is never changed.
- `--print-effective-config` prints the resolved environment and arguments before any device work.
- `=0` (or the listed `--no-*` flag) turns a default-on item off.
- A missing precondition (pack, library, memory) drops its item and prints one line on stderr.
- Pair apps need the same value on both ranks.

<a id="profiles-exact-vs-fast"></a>

## Lever registry

The [generated lever reference](levers/README.md) inventories `STRIX_*` switches
with their types, recorded defaults or owning sites, tier metadata and documentation.
`tools/levers_registry_gen.py` updates it and the compiled `levers_registry.inc`
from the switch census. Change the owning declaration and regenerate both.
The inventory records switch metadata. Profile rows govern qualification,
admission and tier defaults. CLI and serving publish the resolved values through
`strix::levers`. Use `levers::raw()` or governed `envcfg` accessors in consumers and
inspect `--print-effective-config` to check which values the route applied.

The census misses `STRIX_MTP_RESIDENT_WINDOW` because the runtime passes its name to
`envcfg::flag` through the `mtp_resident_window_env` constant. See the
[resident verification control](engine/speculative/decode-defaults.md#resident-verify-windows-on-by-default)
for route admission, defaults and rollback.

## Profiles and automatic admission

`--profile exact|fast|turbo` sets the requested tier. EXACT preserves the engine's declared reference
identity (BASE where the engine names a device reference). FAST admits rows in their recorded regimes.
TURBO is opt-in and inherits eligible FAST rows. Some backends project TURBO onto their FAST column.
Each lever's own switch restores its incumbent in the selected tier.

With an omitted profile, `strix run` and asset-based `strix-serve` normally apply the TOML preset.
A backend listed for the selection in `[presets.native_resolution]` resolves it in the native executable.
The top-level launcher and shell accept `exact`, `fast`, `turbo` and `quality`. On native parsers that
accept the explicit word `default`, it aliases EXACT. Use the same entry point for inspection and execution.

| Model | TOML `presets.default` | Omission and tier details |
|---|---|---|
| Qwen4-35B-A3B | EXACT | HIP launch, serve and direct decode with a recognized Qwen4 target resolve EXACT. Explicit EXACT goes through native HIP. See [tier defaults](models/qwen4-35b-a3b.md#tier-defaults). |
| Qwen3.8-Flash-Next | FAST | Native HIP also resolves FAST. See [HIP and CUDA](models/qwen3.8/README.md#tier-defaults). |
| Qwen3.8-27B | FAST | [HIP and CUDA](models/qwen3.8-27b/README.md#tier-defaults) |
| DeepSeek V4.1 Flash | FAST | [HIP pair and CUDA](models/deepseek-v4.1/production-defaults.md#product-profiles) |
| GLM-5.3 Flash | FAST | [HIP pair and CUDA](models/glm-5.3/README.md#tier-defaults) |
| MiniMax M3.1 Flash | FAST | [HIP pair](models/minimax-m3.1/README.md#tier-defaults) |
| Hy4-flash | FAST | Native HIP rank and HTTP resolve FAST. See [route admission](models/hy4-flash/README.md#serving-routes). |
| Inkling 2 Mini | FAST | Native HIP and CUDA generation resolve FAST. See [tier defaults](models/inkling2-mini/README.md#tier-defaults). |
| Inkling 2 Small | FAST | [Host inspection](models/inkling2-small/README.md). Generation and serving are pending. |
| Nemotron 3.5 Bolt E4B | FAST | Preset-driven launch uses FAST. Native Gemma4 decode and serve use EXACT. See [profiles](models/nemotron-3.5-bolt-e4b/README.md#profiles). |
| ERNIE 5.5 Flash Preview | FAST | Native HIP rank and HTTP resolve FAST. See [tier defaults](models/ernie-5.5-flash-preview/engine-bind.md#tier-defaults). |

The [shared resolver](../src/profile/model_preset.cpp) also supports opt-in
[quality presets with extra depth](engine/loop-and-quality.md) for models that declare them.
Native family-specific quality modes, such as Nemotron's EXL3 selection, are described in the model guide.

### Inspect the effective configuration

Use `--print-effective-config` with the same model, backend, tier and flags as the intended
launch. It reports the decision with the information known at inspection time. Unknown
prompt lengths, live lanes and load-time memory may leave entries pending. A pack can be kept
resident for eligible requests across the instance's capacity, while each request selects it
only inside its own measured band.

A requested lever that falls back records one `strix-decline/v1` line with the lever,
requested and effective values, origin, regime and reason. Origins include resolution,
load, request, memory, conflict and backend. The profile receipt includes `declined` when
populated. Where the serving adapter exposes the record, check `/v1/capabilities` for startup
decisions and the response's `strix` object for the applied request policy.

### Promotion manifest

New sealed promotion rows pair held-out quality evidence with an interleaved timing receipt.
The resolver matches the lever and identity to the tier and execution regime, including the
device product, pack content identity, route and rank count. A row applies only when that key
and its measured band match. The checked-in
[promotion manifest](../data/profile/promotion-receipts.json) currently has an empty
`promotions` array. Existing admitted rows come from the recorded profile tables.

## All-on: `--all-on` (`STRIX_ALL_ON=1`)

`strix run|serve ... --all-on` and `strix-serve --all-on` turn on every lever of the catalogue that is qualified for
the resolved tier, the regime band and the backend but is still an explicit option. It is one shared resolver
(`strix/profile/all_on.hpp`) fed by the `all_on` objects of [optimizations.json](optimizations.json).

- EXACT: exact levers only, the result stays bit-exact. FAST: exact levers plus lossy levers whose gate v2 verdict is
  pass. TURBO: everything, each lossy line with its stated quality. A lever of a looser tier is never switched on.
- The all-on bundle leaves KV precision to the route's tier policy or explicit `--kv`
  setting. See [KV formats and defaults](architecture/07-state-kv-and-recurrence.md#shared-kv-and-tier-policy).
- Output: `all-on: tier=... backend=... levers=N`, then one line per lever,
  `lever NAME source=default|all-on|refused [reason=...]`. `refused` carries the reason: incompatible with another
  lever, a missing requirement, a band the lever is not qualified for, a failed or pending gate, an unmet
  precondition, a measured losing regime, or `unclassified` (a catalogue row without a complete classification; it
  stays off).
- Preconditions: every classified lever states them (`needs`, `[]` for none): entries that must all hold, each a list
  of alternatives `env:NAME`, `env:NAME=VALUE`, `arg:FLAG` (an engine argument of the launch) or `model:KEY=VALUE`
  (the model description). An unmet one refuses the lever with `reason=precondition ... unmet: WHY`, so the switch
  never asks the engine for something the launch cannot run (for example low-bit arithmetic without resident q4 / q6
  weights).
- Losing regimes: a lever measured slower than without it in a phase / length band (`slower`, with its receipt) is
  not turned on there. A launch without a band covers every phase and length, so such a lever is refused unless
  `--all-on-band` names a regime outside the losing one.
- EXACT means bit identity: under `--profile exact`, an exact-class lever whose device identity is not yet receipted
  (`identity: pending`) is refused with `reason=identity pending`; FAST and TURBO take it, marked `identity=pending`.
- One record with the engine: the switches the resolver exported are listed in `STRIX_ALL_ON_LEVERS` (`LEVER:ENV`, or
  `LEVER:--flag` for an argument lever); an engine whose own admission does not engage one prints
  `all-on: lever NAME source=all-on applied=no reason=...`.
- `--all-on-band any|prefill[:N]|decode[:N]` (env `STRIX_ALL_ON_BAND`) states the regime; band-limited levers need it.
- An environment variable you set always wins (`source=default reason=explicit setting kept`).
- `--dry-run` prints the lines and the lever arguments without exporting anything.

## The regime rule

The engine picks a kernel family by the number of rows in flight, not by model.

- **Decode at one row** is bound by memory bandwidth. Each weight is read once per token.
  The engine uses the smallest weights it can read: trellis/EXL3 packs (`STRIX_DS41_TRELLIS`, the EXL3 packs of MiniMax, GLM and Nemotron `quality`).
- **Wide verify and batched decode** (MTP, DSpark, several slots) multiply rows per weight read.
  Past a row threshold the matrix-core and integer paths win. The thresholds are toggles:
  `STRIX_INTPREFILL_DENSE_ROWS` (qwen, 512), `STRIX_QPF2K_DENSE_MIN_ROWS` (qwen, 1024 or 512 by site),
  `STRIX_GLM_PF_WMMA_ROWS` (glm, 64), `STRIX_MM_PF_ASYNC_MIN_ROWS` (minimax, 2048),
  `STRIX_GLM_PF_EXACT_X_MIN_ROWS` (glm, 64; 32 with FAST WMMA).
- **Prefill** is bound by compute. It uses the integer and matrix-core paths, and the FAST profile adds the bit-changing ones.

The crossover depends on the ratio of compute to bandwidth. On gfx1151 that ratio is fixed, so the thresholds are fixed.
On other hardware, move them:

| Hardware differs by | Effect | What to try |
|---|---|---|
| More memory bandwidth (discrete GPU, HBM) | One-row decode is cheaper; small packs matter less | Higher-precision packs; disable trellis with `=0` and compare |
| More WMMA / INT4 throughput | Integer paths win at fewer rows | Lower the `*_MIN_ROWS` / `*_DENSE_ROWS` thresholds |
| Less WMMA / INT4 throughput | Integer paths win only at many rows | Raise the thresholds, or `=0` to keep the exact path |
| Less memory | KV, prefix cache and draft model compete with weights | Smaller prefix-cache budgets, `--slots`, `--prefill-rows N` |
| Faster or slower interconnect | Changes when overlap and splitting pay off | The pair transport switches below |

## CLI flags by area

The tables below list the curated flags. The full list of environment variables follows in the
[environment index](#environment-index).

### Memory and KV

| Flag | Engine | Default | What it does | When other hardware wants it |
|---|---|---|---|---|
| `--residency register\|copy` | qwen | `register` | Registers weights in place instead of copying. Needs a high `RLIMIT_MEMLOCK`. | `copy` when pinned memory is limited or on a discrete GPU with its own VRAM. |
| `--serve-memory-budget-bytes` | qwen | auto | Caps serve memory. | Lower on boxes with less than 128 GB. |
| `--known-prefix-*` | qwen | auto | Budgets for the known-prefix cache. | Lower with less memory. |
| `--prefix-cache on\|off` | qwen-rtx | on | Prefix cache. | Off when VRAM is tight. |
| `--no-prefix-cache`, `--no-prefix-disk`, `--prefix-cache-mb`, `--prefix-cache-dir` | deepseek serve | on | Prefix cache in RAM and on disk. | Smaller `--prefix-cache-mb` with less memory; move `--prefix-cache-dir` to fast storage. |
| `--prefix-cache-ceiling-mb` | deepseek serve | 1024 MiB or `--prefix-cache-mb` | Host cache all servers of one user on a host may reserve; a request that does not fit fails at startup. | Raise it when two ranks share one host (at least twice `--prefix-cache-mb`). |
| `--capacity`, `--slots` | minimax / deepseek serve | per model | Context per slot and number of slots. | Fewer slots or less capacity with less memory. |
| `STRIX_DS41_COPY15=1` | DeepSeek V4.1 cohort | off | Try up to 15 history tokens before DSpark in eligible greedy context-draft rounds. The target verifies every proposal. | Unset or set to `0` to restore the usual copy selector. |
| `--prefill-rows auto\|N` | deepseek serve | `auto` | Prefill piece size that fits both ranks after weights and drafter. | Set `N` when auto refuses, or to trade memory for prefill speed. |

### Prefill

| Flag | Engine | Default | What it does | When other hardware wants it |
|---|---|---|---|---|
| `--block-schedule default\|tail-large` | qwen-rtx | `tail-large` | Order of blocks in the large kernels. | `default` on GPUs with a different CU count. |
| `--prefill-tile-feed bulk\|lsu` | qwen-rtx (dense 27B decode CLI, FAST4 prefill) | `lsu` | Stage feed of the FAST4 tile GEMMs: `bulk` = a producer warpgroup with bulk copies (opt-in), `lsu` = incumbent per-thread copies + one CTA barrier per stage. Same bits in the operator fixture. [Details](optimizations.md#qwen-dense-cuda-fast4-tile-bulk-feed) | Keep `lsu` until end-to-end prefill qualification. |
| `--prefill auto` | glm | `auto` | Picks the prefill path. | - |
| `--prefill-chunk N` | glm | 512 | Prefill chunk size in rows. | Larger with more compute; smaller with less memory. |
| `--prefill-route windows\|large`, `--prefill-chunk N` | qwen-rtx (27B spec CLI) | `windows` | `large`: the prompt goes through the decode CLI's large prefill (`--prefill-chunk N` rows per chunk; 0 = engine default) and its rows feed the MTP chain. Opt-in, not yet measured against `windows`. | - |
| `--prefill-path device` | deepseek serve | `device` | Prefill on the GPU. | - |
| `--wide-exact N` | qwen (27B HIP decode app) | off (16-row windows) | EXACT prefill windows of N rows, every row bitwise the 16-row result; only when every large dense projection is IU4 (other formats resolve to 16 rows). `--wide N` (> 16) is the FAST wide class. [Details](optimizations.md#qwen27-hip-decode-step). | 64 measured best on Strix (exact attention costs more per row in wider grids). |
| `--prefill-rows N`, `--prefill-exact` | qwen (27B HIP spec app) | 64-row EXACT windows (IU4 dense projections; 16 rows otherwise) | `--prefill-rows 16` = 16-row windows; N > 16 = the FAST wide class unless `--prefill-exact` is given. [Details](optimizations.md#qwen27-hip-decode-step). | - |
| `--profile exact\|fast` | qwen (27B HIP decode and spec apps) | `exact` (= `default`) | Tier word; `exact` changes nothing. `fast` selects 64-row FAST wide prefill windows once its composite gate passes; until then it is pending (reported, not applied) unless `--allow-pending`. `--wide N` / `--prefill-rows N` win over the word. | Pair app: not bound (its `--wide 512` is already the FAST class). |
| `--vision FILE` | deepseek serve (rank 0) | off | Image input: loads the vision GGUF and accepts `image_url` parts. Needs `--prefill-path device`. [Image input](engine/vision.md). | - |
| `--vision PATH` | hy4 serve (one node) | off | Image input: loads a checkpoint dir, safetensors shard, or GGUF mmproj (`make_vision_stack_from_path`, `bind_api`, `[12, 10, 10]` M-RoPE; text-only bit-identical). Refused with `--pair-cut` or `--tp2`. [Hy4 serving routes](models/hy4-flash/README.md#serving-routes). | - |
| `STRIX_VISION_RESIDENT` | deepseek serve | 1 | `1`: the image tower is uploaded at start; `0`: on the first image. | `0` to keep the memory free until an image arrives. |
| `STRIX_VISION_CPU` | glm serve (rank 0), `strix-glm5-vision-hip` | 0 | `1`: the image tower runs on the shared FP32 host reference (`vision-ref-f32`) where the device tower (`--profile fast` / `turbo`, class FAST) would run. [Image input](engine/vision.md#glm-53-flash). | `1` to restore the reference rows. |
| `STRIX_VISION_CACHE_MIB` | deepseek serve | 256 | Size of the image embed cache in MiB; `0` disables storing. | Larger when the same images repeat. |

### Decode, MTP and DSpark

| Flag | Engine | Default | What it does | When other hardware wants it |
|---|---|---|---|---|
| `--mtp-bundle`, `--rope-yarn 2\|4 --context C` | qwen | - | MTP draft bundle; YaRN for long context. | - |
| `--scl off\|on\|on:k=v,...` | shared | `off` | Optional quality lever outside the tiers ([SCL](optimizations/scl.md)). | - |
| `--prelaunch 0\|1` | qwen-rtx (dense 27B spec CLI) | `0` | Launches the verify behind the device-fed MTP draft (same ids). | - |
| `--mtp-catchup kv\|full` | qwen-rtx (27B spec CLI) | `kv` | K/V-only MTP catch-up: catch-up chunks whose outputs nobody reads write only the MTP K/V (same K/V, same drafts). `full` = the full MTP pass (off switch). [Details](optimizations.md#qwen27-cuda-mtp-kv-catchup) | - |
| `--mtp 0\|1` | glm | resolved (see `--print-effective-config`) | Turns the MTP draft off or on. | `0` when memory is short. |
| `--identity r1b\|r1` | glm | `r1b` | Decode identity. | `r1` to compare. |
| `--dspark`, `--no-dspark`, `--dspark-vocab auto\|full` | deepseek | on when the draft is found | DSpark speculative draft. | `--no-dspark` when memory is short. |
| `--dspark-ranks` | deepseek | 2 | Ranks that run the draft. | - |
| `--dspark-max-inflight` | deepseek | 4 | Requests in flight before the draft turns off. `0` = always draft. | Higher with more compute per row. |
| `--dspark-mode off\|auto\|on`, `--dspark-prior` | minimax | `auto` (`STRIX_MM_SERVE_DSPARK`) | DSpark draft. | `off` when the draft does not fit. |

### Pair transport

| Flag | Engine | Default | What it does | When other hardware wants it |
|---|---|---|---|---|
| `--transport usb4auto\|usb4gpu` (prefill: `usb4-auto`\|`usb4-gpu`) | deepseek pair | `usb4auto` | USB4 transport. `usb4gpu` uses GPU-direct streams when the driver offers them, else the host path. | Other interconnects need their own transport. |
| `--peer-timeout` | deepseek serve | 120 | Seconds to wait for the peer. | Higher on slow links. |
| `--transport usb4gpu\|usb4auto\|usb4-auto\|tcp`, `STRIX_QWEN_PF_PIPE_TRANSPORT` | qwen pair prefill | `usb4auto` | The striped USB4 host path, the route of the two-node device receipt (identical tokens to one node). `usb4gpu` routes large seam payloads through the communicator size router with control/CRC/ACK on the host; its native bitwise/TTFT gates are pending. Both ranks must agree. | [Routing evidence](coord/transport-routing.md). |
| `--transport usb4gpu\|usb4-auto` | minimax serve | `usb4gpu` | Routed GPU-direct for large communicator messages, host for ≤64 KiB; host-only fallback when unavailable. Keep XFER decode; PFX stays rank-only. `usb4-auto` forces host and retains the qualified session-cache route. | [Regimes and qualification limits](coord/transport-routing.md). |
| `--tp-attention`, `--no-tp-attention` | deepseek | on | Splits attention across the two ranks. | Off when the link is slow relative to compute. |
| `--engram-direct`, `--engram-mapped` | deepseek | `direct` | Engram table access. | `mapped` when memory is short. |
| `--decode-xch xfer\|comm`, `STRIX_GLM_DECODE_XCH` | glm | `xfer` (`comm` in baseline) | Decode exchange mode. | Compare both on a different interconnect. |
| `--wb-defer`, `--wb-stream`, `--ce-pacing` (`--no-*`) | deepseek-rtx | on | Write-back and copy-engine pacing. Also `STRIX_DS41_WB_STREAM`, `STRIX_DS41_CE_PACING`. | Off on links where the copy engine is not the bottleneck. |
| `--tp-rank 0\|1`, `--tp-transport`, `--tp-rates A,B`, `--tp-trip-us`, `--tp-gap-us`, `--tp-force` | qwen dense decode (HIP) | off (one node) | Exact tensor-parallel decode over two ranks: column / head shares, exact gathers. Placement by the shared planner from the one-node pass measured at start-up and the probed trip (`plan:` line; a losing plan decodes one node on both ranks). `--tp-rates` (GB/s per rank) overrides the topology rates, `--tp-trip-us` the measured trip latency, `--tp-gap-us` gives the measured host gap per join of the staged route (unknown = the split is refused), `--tp-force` keeps the group when the planner says it loses. [Entry](optimizations.md#qwen-27b-exact-tensor-parallel-decode-over-two-nodes). | Per-rank rates come from the topology declaration; a same-box pair measures its own trip at start-up. |
| `--topology FILE --node ID`, `STRIX_TOPOLOGY` | qwen dense decode (HIP) | none | Topology declaration read for the tensor-parallel rates (`memory_gbytes_ps` of both nodes). | Declare each node's measured memory rate. |
| `STRIX_PAIR_DECODE_RELAY=0` | qwen pair prefill (HIP) | on | After the layered prefill, moves each stage's layer state once to a node that holds the whole model and decodes there (exact; decode +5.7 % at 8K); `=0` keeps the layer-owned decode. [Entry](optimizations.md#qwen-27b-pair-prefill-decode-relay-to-one-node). | When one node holds the whole model and the layer split serialises decode. |
| `STRIX_TP_CHANNEL=0` | qwen dense decode + `strix-hy4-rank` (HIP, `--tp-rank`) | on | `=0` restores the staged route (host wait per gather). On: carries the tensor-parallel gathers on the shared device-waited channel: no host wait per gather; the last messages are checked at the end of the run. Same bytes, same slots, same join kernels. [Entry](optimizations.md#qwen-27b-exact-tensor-parallel-decode-over-two-nodes). | Any pair whose host wait per gather costs more than the channel's progress thread. |
| `STRIX_TP_XPORT_DEPTH`, `_FOLD`, `_PUBLISH`, `_CRC` (`0\|1\|deferred`), `_TX_MEM`, `_RX_MEM`, `_PROGRESS_CPU`, `_CRC_CPU`, `_IDLE_SPIN_US`, `_TIMEOUT_MS`, `_TEST_CORRUPT`, `_EAGER` | qwen dense decode (HIP, channel route) | channel defaults (deferred CRC above 1 KB) | Settings of the channel the gathers ride: ring depth, publication, integrity check, buffer memory, progress / CRC CPUs, idle spin, peer timeout; `_TEST_CORRUPT` injects a corrupt message (tests only). Both ranks must agree. | Pin the progress CPU away from the engine's host thread on busy hosts. |
| `STRIX_DS41_OB_SPLIT=K` | deepseek | off | Splits the o_b exchange into K chunks that overlap compute. Exact. Slower on the host path. | Try on a faster interconnect or with GPU-direct. |

Pair setup: [pair-setup.md](pair-setup.md).

### Exact vs FAST

| Flag | Engine | Default | What it does |
|---|---|---|---|
| `--profile exact\|default\|fast\|quality` | qwen, deepseek pair, gemma4/nemotron, glm rank | `exact` (= `default`) | See [Profiles](#profiles-exact-vs-fast). |
| `--profile` (bare) | glm rank | off | Kernel timing; preserved alongside named profiles. |
| `--profile NAME:PROMPT.u32:STEPS` | minimax rank | off | Timed session, not a product profile. |
| `--allow-pending` | pair apps | off | Lets `fast` apply rows that are not qualified yet. |
| `--print-effective-config` | all | off | Prints the resolved configuration and exits before device work. |
| `STRIX_DS41_BASELINE=1` | deepseek | off | Turns off every production default. Runs the plain command as it ran before. |

### Shared core and INT4 (opt-in)

All of these are off by default. With them off, every engine runs the same kernels and launches as before
the shared tiled core (`src/core`) landed, with the same bits.

| Switch | Engine | Default | What it does |
|---|---|---|---|
| `STRIX_DS41_PF_CORE=0\|moe\|dense\|1` | deepseek | per form | Which prefill products run on the shared tiled core instead of the DeepSeek kernels: `moe` = expert gate/up and down, `dense` = the dense Q8_0 x A8 products, `1` = both, `0` = none. Same bits either way. Unset: the shared core where the rank fixture measures it faster, the Q8_0 gate/up (-0.6..-2.2 %) and down (-6.0..-7.2 %) of the shared expert (-2.8..-3.9 % for both), and only in 16-row batches with `STRIX_DS41_FAST_MOE` off and `STRIX_DS41_PREFILL_STAGE` not `1`, and the routed IQ2_XXS gate/up for hidden widths that are a multiple of 1024 (-7.1..-8.2 % at 2048 / 4096 / 8192 rows; other widths keep the DeepSeek kernels) and Q2_K down (-2.4..-3.4 %), which run there without the LDS weight tile so that two workgroups share a WGP; the dense products stay on the DeepSeek kernels. Resolved once per run; any other value, the empty one included, is rejected. |
| `STRIX_DS41_FAST_I4=1` | deepseek | off | Draft lossy prefill: GGUF expert weights decoded in the kernel to INT4, A8 input requantized to A4. Runs on the shared core. `STRIX_DS41_FAST_I4_SCOPE=all\|gu` picks gate/up/down (default) or gate/up only. Not quality-qualified. |
| `STRIX_GLM_MODEL_FORMAT=fast_i4` | glm | `exl3` | Lossy format: the routed gate/up experts of the late MoE layers are stored as INT4 (W4A4 prefill, W4A16 decode), their EXL3 copy is released. Refuses the exact identities and runs only on top of the FAST prefill (`STRIX_GLM_PF_WMMA=1`). Not a qualified FAST lever: FAST gate v2 against the exact reference (4 windows x 255 rows of 2K-token prompts, one-FP16-ulp null) fails the pooled bars for every arm, the exact null included (null KL 0.141), so no GLM prefill lever can pass it as written. With the former 27-layer set (ordinals 15-41) two windows fail beyond 1.5 x the null and pooled top-1 drops to 0.898; with the default 17-layer set (ordinals 25-41) every window passes that FAST alone passes (pooled KL 0.132, top-1 0.926, FAST alone 0.130 / 0.931). Earlier v1 receipt of the 27-layer set against FAST: prefill logits KL 0.0145, top-1 95.4 %, NLL -0.002; teacher-forced decode tokens KL 0.0098, top-1 94.8 %; prefill 8K -2.0 %, 32K -3.2 %; plain and MTP decode speed unchanged. The 17-layer set's prefill speed is not measured. |
| `STRIX_GLM_FAST_I4_EXL3_LAYERS=<list>` | glm | `0-24` | With `fast_i4`: MoE layers (ordinals, ranges `a-b`, or `none`) that keep the EXL3 routed experts. An early INT4 layer costs a saturating quality step, late layers are cheap. `0-24` (INT4 on ordinals 25-41) passes every FAST gate v2 window; `0-14` fails two windows; INT4 on every layer fails. |
| `STRIX_GLM_FAST_I4_SCOPE=gate_up\|all` | glm | `gate_up` | With `fast_i4`: which routed matrices are INT4. `all` adds the down projection (8K warm prefill -3.6 % against FAST; thinner quality margin). |
| `STRIX_GLM_FAST_I4_SCALE=fast_full\|legacy` | glm | `fast_full` | With `fast_i4`: weight scale rule of the load-time conversion. `fast_full` uses the full nibble range [-8, 7] at 0.9 of the non-clipping scale (weight error 0.0095 against 0.0115 for `legacy`, same conversion time). |
| `STRIX_GLM_FAST_I4_PAIRED=0` | glm | on | With `fast_i4` and scope `gate_up`: turns off the paired gate/up kernel (one kernel reads the gate and up INT4 weights and its SwiGLU epilogue writes the down input) and runs the separate gate, up and activation calls. Same output bits either way. |
| `STRIX_GLM_I4_CHAIN_GSAVE=1` | glm | off | With `fast_i4`, scope `all` and `STRIX_MOE_I4_CHAIN=1`: the paired gate/up GEMM keeps its first-pass gate values in the call's gate/up rows instead of registers, so gate/up and down share one tile plan and one tile list. Same output bits. Off by default: on this model's shapes the register form (gate/up on 64-row tiles, down on 128-row tiles) measured 3-7 % faster per call. `STRIX_MOE_I4_CHAIN_GSAVE=0` forces the register form in every engine. |
| `STRIX_GLM_PF_SCORE_SEQ=1`, `STRIX_GLM_PF_SCORE_BLOCK=<1..8>` | glm | off, `1` | Quality harness (`STRIX_GLM_PF_SCORE_LAST`): one score file per prefill call, and rows per head call. Measurement only. |
| `STRIX_GLM_PF_STREAMS=1` | glm | off | Single compute stream for the seqpar TP2 prefill schedule. Same bits; not faster in the first samples. |
| `STRIX_MMX_MODEL_FORMAT=fast_i4` | minimax | `exl3` | Draft lossy prefill: each MoE layer is converted to INT4 during prefill in two reusable buffers (+3.6 GiB); decode stays on EXL3. See [MiniMax grouped prefill](minimax-grouped-prefill.md#draft-fast_i4). |
| `STRIX_MM_IU4_LAYERS` | minimax | unset | Explicit absolute MoE layers for transient IU4 prefill, for example `38-59`. This selection overrides `STRIX_MMX_FAST_I4_EXL3_LAYERS`. `none` disables IU4. An explicit `STRIX_MMX_MODEL_FORMAT=exl3` takes precedence. |
| `STRIX_DS41_PREFILL_LEASE=1`, `STRIX_DS41_ENGRAM_DEVICE_READY=1`, `STRIX_DS41_SEED_EARLY=1` | deepseek | off | Prefill structure options (lease-fenced exchange, per-layer Engram readiness, early draft seed). Same bits; no gain measured yet. |
| `STRIX_DS41_PREFILL_LEASE_PERSIST=1` | deepseek | off | Each distributed prefill first exchanges a versioned offer on the communicator. Both ranks must enable `STRIX_DS41_PREFILL_LEASE=1` and be eligible to use a Channel. A veto keeps both on the communicator. Persistent Channels stay idle after draining. Reuse requires two matching generations on unchanged bindings. An unclean end or `DevicePrefill::release_lease()` drops the resident Channel. See `strix/dist/transport_lease.hpp` and `strix-deepseek41-prefill-lease-tests`. Device qualification is pending. |

### Debug only

These flags do not change the output. They add checks, traces or timing. Do not use them for benchmarks.

| Flag | Engine | What it does |
|---|---|---|
| `--timing` | various | Per-stage timing. |
| `--verify-trace` | decode apps | Traces verify steps. |
| `--xb-check`, `--decode-check` | various | Compares against a reference path. |
| `--resume-check*` | serve | Checks state after resume. |
| `--selftest`, `--idcheck` | various | Self tests and identity checks. |

Environment variables whose names contain `TRACE`, `DUMP`, `DEBUG`, `LOG`, `PROBE`, `TIMING`, `CHECK` or `STATS` are debug only.

## CMake options

| Option | Default | What it does | When other hardware wants it |
|---|---|---|---|
| `STRIX_HIP_ARCHS` | `gfx1151` | GPU targets to build, separated by `;`. | Set your architecture. Kernels are tuned for gfx1151. |
| `STRIX_FAMILY_DEEPSEEK41` | ON | Builds the DeepSeek V4.1 family. | - |
| `STRIX_FAMILY_GLM5` | OFF | Builds the GLM-5.3 Flash engine. | - |
| `STRIX_FAMILY_MINIMAX` | OFF | Builds the MiniMax modules. | - |
| `STRIX_FAMILY_GEMMA4` | OFF | Builds the Nemotron 3.5 Bolt family. | - |
| `STRIX_FAMILY_H3` | OFF | Builds the H3 family. | - |
| `STRIX_DS41_TRELLIS`, `STRIX_DS41_TRELLIS_LIBRARY`, `STRIX_DS41_TRELLIS_INCLUDE_DIR` | OFF | Links the trellis library for DeepSeek dense packs. Without it the packs are skipped. | Most useful when bandwidth limits decode. |
| `STRIX_DS41_PREFILL_FP16_DENSE` | OFF | Dense FP16 prefill when the hipBLASLt backend is available. | GPUs with fast FP16 matrix cores. |
| `STRIX_DPP_REDUCE` | OFF | Exact DPP exchanges in guarded Qwen reductions. | Try ON on RDNA GPUs with DPP; leave OFF elsewhere. |
| `STRIX_MINIMAX_GU4_SCALAR` | ON | Exact MiniMax gu4 MoE expert addressing. OFF builds the former reader. | - |

## NemoChonk Nano GGUF

The Nano GGUF CLI and HIP HTTP server default to `--profile turbo`. Use
`--profile fast` to retain the previous HTTP tier. Only HIP gfx1151 wave32
enables both of these switches automatically in TURBO. EXACT and FAST
defaults are unchanged for both switches.

- `STRIX_NANO_T16_Q8_1=0` disables dense IU4 Q8_1 for ordinary 16-row decode.
- `STRIX_NANO_MULTI_Q8_1=0` disables shared activation packing for eligible
  IU4 GDP, attention and MoE projections at widths 8 and 16 or masked decode.

Restart after changing either switch. Set both to `0` to disable both paths.

`STRIX_NANO_GDP_PANEL_EPI=1` fuses the HIP GDP6 conv1d, SiLU and Q/K L2
normalization directly into the Q/K/V IU4A4 GEMM epilogue (`TileRows=32`,
followed by `fix_prefix<32, false, X>`), eliminating intermediate Q/K/V
writes/reads and the standalone `packed_panel` launch. Off by default and
rejected by the exact profile. Requires fast or turbo with
`STRIX_NANO_DENSE_IU4A4=1`, `STRIX_NANO_GDP6_EPILOGUE=1`,
`STRIX_NANO_GDP_DIRECT_PF=1` and
`STRIX_NANO_GDP_QKV_FP16 == STRIX_NANO_GDP_XCONV_FP16`. Un-normalized Q/K SiLU
values stay in FP32 registers across the wave-pair reduction and are converted
once on store; V is bitwise identical when `QKV_FP16 == XCONV_FP16`, while Q/K
can differ by ~1 ULP from `packed_panel`'s single-wave 4-way FMA order.

`STRIX_NANO_GDP_QKV_FP16=1` rounds the three separate HIP A4 projections to
FP16 in existing Q/K/V scratch before the GDP6 panel reads them. Off by default.
Requires fast or turbo with `STRIX_NANO_DENSE_IU4A4=1`,
`STRIX_NANO_GDP6_EPILOGUE=1` and `STRIX_NANO_GDP_DIRECT_PF=1`.
Other projection paths and ineligible calls retain their existing layouts.
Convolution output precision is independent. Quality gate not run.

`STRIX_NANO_GDP_XCONV_FP16=1` stores the HIP GDP6 convolution output in
FP16 for direct prefill. This experimental switch defaults to off and
is rejected by the exact profile. It requires `STRIX_NANO_GDP6_EPILOGUE=1`
and `STRIX_NANO_GDP_DIRECT_PF=1`. Calls ineligible for either path keep
FP32 storage. The existing scratch allocation is reused.

`STRIX_NANO_GDP_DIRECT_PF_FULL_HEAD=1` selects one 256-thread block per
head when HIP direct GDP prefill is active. It shares Q/K across all 64
values. Experimental and off by default pending native parity and timing.

With `STRIX_NANO_DENSE_IU4A4=1`, two independent HIP load options default off.
`STRIX_NANO_A4_FROM_BF16=1` builds rotated images directly from BF16 with
`mse_s16` before IU4 conversion, including paired gates and GDP6. This
increases load time and peak memory. The default uses IU4 G64 with `amax`.
`STRIX_NANO_A4_SKIP_ROUTER=1` leaves MoE routers on W4A16 during prefill.

`STRIX_NANO_GDP_BETA_ALPHA_A4=1` enables an experimental 96-row HIP A4
projection for 24-head GDP prefill. It defaults off and requires fast or
turbo with `STRIX_NANO_DENSE_IU4A4=1` and `--dense-fmt iu4`. On a dense A4
activation cache hit, the GEMM writes compact beta and alpha outputs.
Fused GDP6 paths take precedence. Projection timing charges both to beta.

`STRIX_NANO_GDP6_SINGLE_A4=1` opts into experimental HIP GDP prefill with
`STRIX_NANO_DENSE_IU4A4=1`. Restart to build one additional 18,528-row image
per eligible layer. This requires 24 local heads, six projections of the selected type
and an input width divisible by 128. Prefill with at least 16 tokens can use
one activation pack and one GEMM followed by six strided copies. The image
and contiguous output scratch cost extra memory. Ineligible calls retain
the existing dispatch. The switch defaults off and has no device qualification.

`STRIX_NANO_ROUTE_DEDUP128=1` combines HIP wave32 routing and two-word
slot masks for single-rank Nano target batches of 5–8 rows with at most
512 experts and 128 slots. Expert order follows first occurrence.

`STRIX_NANO_GDP_QK_GATES=1` combines HIP wave32 Q/K normalization and
gate preparation for 2–8 rows when the separate Q/K pass is active.
Convolution completes first. Both experiments target bitwise identity
and await device qualification. Each defaults to `0` (separate launches).

`STRIX_NANO_B17_FULLHIT16=1` opts into packed HIP Q8_1 B17 projections for
16-token decode when an expert occurs exactly once per token. Other experts
retain the mask path. Default off pending device identity and timing checks.
Set to `0` and restart to restore the incumbent.

`STRIX_MOE_B17_UP_READAHEAD=1` lets the shared B17 Q8_1 dedup128 W1 kernel
load the next expert's block before the current FP32 reduction and store.
Applies to rows of at most 32 blocks. Combines with eligible W1 transpose.
The reduction order is unchanged. Default off pending device identity and timing
checks. Set to `0` and restart to restore the incumbent schedule.

`STRIX_MOE_B17_W1_TRANSPOSE=1` opts into the transposed B17 W1 epilogue in
`src/moe_core/moe_q8_1.cuh` (bit-exact FP32 reduction order, one lane per
row-slot). Single-hit tiles write directly without workgroup barriers.
Dedup128 uses the direct path for latent widths above 1024. The transpose
is disabled on 16-token batches when `STRIX_NANO_B17_FULLHIT16=1`.
Default off pending gfx1151 spill/timing checks on ROCm core-10.2. Set to `0`
and restart to restore the incumbent.

Both experimental HIP prefill switches below default to off. Set to `0`
and restart to restore the incumbent. Neither path is qualified for EXACT.

- `STRIX_NANO_DSA_TOPK=1` retains index keys from row zero for contexts
  above 2048. Contiguous single-request, single-rank gfx1151 wave32 WMMA
  prefill uses dense attention through 2048 visible keys and selected
  16-head attention thereafter. Decode retains its existing attention.
- `STRIX_NANO_DSA_SELECTED_64=1` opts into experimental 64-key WMMA/DPP
  attention for the selected suffix of Nano DSA top-k prefill. It defaults
  off. Unsupported cache layouts or unavailable FP16 scratch retain the
  existing selected attention path.
- `STRIX_NANO_MOE_DUMP_LAYER=N` (zero-based, unset or -1 disables) replays B17
  alongside HIP REGW on each admitted prefill at layer N. Requires uncaptured
  execution and extra scratch. Stderr reports FNV-1a hashes and the first
  differing byte (-1 for equality) in sorted Up and Down outputs. A Down
  difference isolates Down only when Up matches. Exclude these runs from timing.
- `STRIX_NANO_MOE_DEDUP256_T16=1` opts single-slot HIP B17 batches of 9–16
  rows into Q8_1 dedup256 when MoE Q8_1 is enabled. This experimental
  arithmetic differs from grouped regw. Unset or set to `0` before startup
  to restore grouped dispatch. Device qualification is pending.
- `STRIX_NANO_MOE_REGW=1` selects register-weight B17 up and down ahead
  of VAR16 on single-rank gfx1151 wave32 prefill with both widths divisible
  by 256 and at most 65535 routed slots. Other layouts keep their dispatch.
- `STRIX_NANO_MOE_REGW_FAST_UP16=1` experiments with approximate squared
  tanh on REGW Up with clamp 16. Off by default and unavailable in exact.
  Requires REGW. Device accuracy, quality and speed gates remain open.

`STRIX_NANO_MOE_VAR16=1` selects experimental HIP B17 routed prefill with
16–112 rows per tile. Up and down share sorted slots and a tile list.
This overrides BM32 and BK64 on that path. Default off pending device
identity and timing checks. Set to `0` and restart to restore prior selection.

`STRIX_NANO_MOE_MASK6_TILE16=1` selects 16 hits per tile for both HIP Q8_1
decode projections with six-word masks (257–384 routed slots). Four- and
ten-word masks are unchanged. The default stays at eight hits pending
register, spill, identity and timing checks. Set to `0` and restart to restore it.

`STRIX_NANO_SCREEN_HEAD_ROT_BATCH=1` opts into statistical rotated screening
for full-width solo Nano TURBO IU4 greedy decode with 2–8 concurrent slots
and drafting disabled. Leave `STRIX_NANO_SCREEN_HEAD_ROT` unset for automatic
admission. The batch shares post-scan launches and rescores candidates in
vocabulary order. Unset the batch switch or set it to `0` and restart to
restore the incumbent. Device timing and TURBO quality remain unqualified.

`STRIX_NANO_ROUTE_COMBINE_FAST=1` selects experimental multiwave routing and
register-resident RMSNorm combine for single-row Nano target execution on
gfx1151 wave32 under TURBO (512 experts, top 10, latent width 768).
Unset or `0` keeps the incumbent kernels. Restart to change the setting.
Device identity and speed remain unqualified.

`STRIX_NANO_B17_WAVE32=1` opts into four rows per wave for compact interleaved
B17 up projections on HIP gfx1151 with latent width 768 and intermediate
width 4096. Down always uses one row per wave, as does up by default (`0`). This schedule retains the
logical reduction order and awaits native bitwise and performance qualification.

The CLI automatically discovers MTP sidecars only at concurrency one in
EXACT, FAST and TURBO; the HTTP server does the same except single-device HIP
TURBO with `--slots 2..4`, which also defaults `STRIX_NANO_HTTP_K1` on. Batched
decode otherwise defaults to target-only. Discovery
looks for `mtp-*.gguf` in the model's `mtp/` directory, a sibling `mtp/` directory,
then the model directory. Use `--mtp <path>` to select a sidecar (default depth
one) or `--target-only` / `--no-mtp` to skip loading it.

For batched CLI generation, use `--mtp <path>` or `--mtp-draft 1` to opt in.
The latter requests discovery. `--mtp-draft 0` disables drafting. EXACT limits
batched CLI drafting to four slots (eight verify rows).

Nano HTTP supports MTP with `--slots 1`, and single-device HIP `turbo` with
`--slots 2..4` defaults `STRIX_NANO_HTTP_K1` on via `NanoCohortBackend`
(where `C` means live lanes: `C=2..4` draft, `C=5..8` use plain decode). Set
`STRIX_NANO_HTTP_K1=0` to opt out. `exact`, `fast`, non-HIP builds, and
`--slots 5..8` default off; set `STRIX_NANO_HTTP_K1=1` to opt in (`exact` limits
multi-slot K=1 to four slots, and discovery is capped at eight slots). Pair mode
refuses `--slots > 1`, so it cannot opt in to multi-slot K=1. `/status` reports
`multislot_k1_supported=true`.

Single-device, single-request MTP tries an eight-token history match by default
at K=1. Set `STRIX_NANO_COPY_NGRAM=1` to opt in at K=2–5 or `0` to skip lookup.
With `STRIX_NANO_COPY_MAX=1` through `7`, a lookup hit verifies only the
agreed prefix up to that cap. Misses retain the configured MTP depth.
At the default (`0`), copy and MTP share a depth and the predictor fills any remaining positions after the agreed history
prefix. The target verifies the entire window. CLI decode profiling and
speculative timing use the learned predictor.

`STRIX_NANO_COPY15=1` opts single-slot, single-device Nano CLI and stdin MTP
into a separate policy (default off). It supersedes the n-gram and adaptive
depth settings outside profiling and speculative timing. Matches of 16 tokens
allow up to 15 candidates, matches of 3–15 allow up to three. Hits run target
verification only. The next miss repairs skipped drafter KV and drafts one token.
Within COPY15, `STRIX_NANO_COPY_VIEWS=1` requires the matching `tekken.json`
in the model directory (first shard directory for explicit shards). It probes
four-token chains in the original, de-numbered and JSON-escaped prompt blocks
for up to seven candidates before short matches. Long matches retain priority.
Control IDs separate blocks. Set `STRIX_NANO_COPY_VIEWS=0` (default) to disable.
Within COPY15, `STRIX_NANO_COPY15_GRAPH=1` captures target verification and
argmax per row count unless `--no-graph` is set. `STRIX_NANO_COPY15_POOL=1`
retains hidden buffers per sequence up to the peak number of outstanding gaps.
Each slot grows to its largest committed width and is reused only after repair
and the next verification fence. Both default off. Set either to `0` to disable it.
Decode graphs default on (`--no-graph`), including eligible EP2 batches through
eight rows (`STRIX_NANO_EP2_GRAPH_T8=0` restores the four-row limit).
Nano single-sequence verification can prioritize split KV for 9–16 rows with
`STRIX_NANO_VERIFY_SPLIT_KV=1` (experimental, default 0). Rows 9–15 already
use split KV when available. At 16 rows this changes the reduction order.
The master split KV switch and scratch requirements still apply.

Nano HIP `STRIX_NANO_W1_ROW_PACK=1` (experimental, default `0`) enables a
row-interleaved W1 copy for FP32-input B17 dedup128 launches on single-device
gfx1151 wave32. Use `STRIX_NANO_MOE_Q8_1=0` and leave `STRIX_NANO_MOE_SOA`
unset. Startup checks full 768 by 4096 experts and requires room for all
target and drafter copies (17 bytes per block) plus 1 GiB free. Other
launches retain the original weights. Set `0` to disable and restart.
Device identity and performance remain unqualified.

Split KV defaults on in fast and turbo (`STRIX_NANO_SPLIT_KV=0`). Exact mode
forbids it because it changes reduction order. Single-request CUDA turbo enables
fused GDP verification (`STRIX_NANO_GDP_FUSE_VERIFY=0`). The token-changing
`STRIX_NANO_IU4_T3T4=1` experiment remains opt-in.

`STRIX_NANO_IU4_HEAD_SCREEN=1` enables experimental IU4 G64 head screening
for single-rank, single-request Nano target-only generation. The default is off.
The first eight rows set a score floor. Invalid bounds or more than 25% of
rows surviving trigger exhaustive scoring. Device parity and speed are pending.

HIP builds with BLAS overlap the shared FFN with routed expert work by default
for eligible single-rank, four-row multislot batches with IU4_G64_SOA shared
projections. Set `STRIX_NANO_SHARED_FFN_OVERLAP=0` before startup to disable it.
On gfx1151 wave32, eligible 8-row and 16-row batches also overlap by default.
Single-row batches stay serial by default.
`STRIX_NANO_SHARED_FFN_OVERLAP_ALL=0` keeps only four rows and
`STRIX_NANO_SHARED_FFN_OVERLAP_ALL=1` admits 1, 4, 8 and 16 rows when the
master switch is on. Masked decode and two-row verification stay serial.
Wider projections can change arithmetic. Target-only token parity does
not establish bitwise logit identity.

Set `STRIX_NANO_HC_ONE_BARRIER=1` before startup to try a single block
barrier for the fused float4 HC prefill reductions on gfx1151 wave32
(TURBO, width 3072, three lanes). Each wave repeats the final sum.
Unset or `0` keeps the incumbent pending device identity and timing checks.
The startup lever line reports `hc_one_barrier`.

Set `STRIX_NANO_DENSE_REGW=1` before startup to try register-resident IU4 G64
SoA weights on the gfx1151 wave32 TURBO dense x16 prefill path. The default
is `0`. This experiment requires positive multiples of 16 for tokens and
outputs and a positive multiple of 128 for input width. Other shapes retain
their existing dispatch. Native identity and performance remain unqualified.

On gfx1151 wave32, `STRIX_NANO_IU4_GDP6_RETILE` and
`STRIX_NANO_IU4_DENSE_RETILE` default on only for BM=4. Set either to
`0` to disable that retile or `1` to include BM=1. Existing operand and
device checks still apply. CUDA defaults remain off.

Set `STRIX_NANO_ROUND_RATE_PLANNER=1` with `--mtp-adaptive` to choose between
AR and MTP depths by emitted tokens per synchronized round time. This experiment
is off by default and applies to single-slot, single-rank Nano CLI and stdin
requests. AR maintains draft state for later probes. Fixed depth is unchanged.

Set `STRIX_NANO_GRAPH_DEVICE_POS=1` to try device-side token and position
updates during single-rank, multislot target-only CLI graph replay. The default
is off (`0`). Decode profiling retains host uploads. The host checks results
and errors each step and reseeds the graph after slot compaction.

## Environment index

Generated from [optimizations.json](optimizations.json). The area is inferred from the name.
"Kernel paths" are per-kernel choices: each one has an exact default and an `=0` off switch.
Follow the link for the gain, preconditions and off switch. Defaults are shortened; the link has the full text.

### Memory and KV (13)

| Toggle | Engine | Default | Details |
|---|---|---|---|
| `STRIX_DS41_ENGRAM_PAYLOAD_CACHE` | deepseek | auto | [ds-prefill](optimizations.md#ds-prefill) |
| `STRIX_DS41_PREFIX_DIAGNOSTICS` | deepseek | ON: 512 MiB/rank, block 256, reserve ... | [deepseek-pair-agent-prefix-cache](engine/serving/prefix-state-cache.md#deepseek-pair-agent-prefix-cache) |
| `STRIX_PREFIX_CACHE` | qwen | ON on the qualified single tiled-MTP ... | [certified-mtp-subset](engine/serving/prefix-state-cache.md#certified-mtp-subset) |
| `STRIX_PREFIX_QUEUE_PROTECT` | qwen | off | A waiting request holds a reference on the longest compatible host-tier prefix state; eviction skips it until the request is admitted, cancelled or refused (byte cap). |
| `STRIX_SERVE_STARTUP_OVERLAP` | shared serve (bound: minimax) | on | Server start: host-only start work that does not depend on the model weights (the MiniMax drafter file) is read on its own thread beside the weight load and collected where it was read before. Same bytes; `0` keeps the serial start. |
| `STRIX_SERVE_WARMUP` | shared serve (bound: qwen HIP batched serve; DS41 keeps its own `STRIX_DS41_SERVE_WARM`) | on (`0` keeps the lazy start) | Server start: one synthetic prompt of the serve's prefill tile T plus one token runs through the engine's own request path before the server listens (no prefix store, no drafting), so the first-use device scratch of the T row class is allocated at start instead of on the first request. Later requests run the same arithmetic (ids unchanged); costs one T-row prompt at start. Growth that depends on context positions beyond T, and file-backed per-token rows that do not fit in memory, are not covered. If the warm-up request fails (the runner reports it like any failed request), the server still starts, lazily, and the start line says FAILED; an engine fault during it still stops the start. On by default; `0` keeps the lazy start. |
| `STRIX_SERVE_COHORT_WARMUP` | shared serve | on (`0` keeps tile warm-up only) | After a successful tile warm-up, runs short synthetic prompts through up to eight built slots before releasing their decode. The requests use the usual per-slot draft chain and do not store prefixes. |
| `STRIX_SERVE_ROUND_CLASS_PRICE` | shared serve | on (`0` = draft to the structural room, buy rows after drafting, step budget) | A post-draft priced greedy cohort round drafts only the depth class priced from lane acceptance and measured round walls and verifies every drafted row; the HIP MTP binding's FAST/TURBO budget becomes the joint 32 rows. Scheduling only, ids unchanged ([cohort](engine/scheduling/multi-request-cohort.md#pricing-the-draft-depth-before-drafting)). |
| `STRIX_SERVE_LAZY_CONTEXT_DRAFT` | shared cohort | on | Build the context drafter's prompt index at its first round. A greedy request capped at one output skips its draft scratch. Set to `0` before startup to prepare both at admission. |
| `STRIX_PREFIX_CACHE_DISK` | qwen | ON: joining wherever the prefix cache... | [certified-restart-and-in-flight-joining](engine/serving/prefix-state-cache.md#certified-restart-and-in-flight-joining) |
| `STRIX_PREFIX_CACHE_DURABLE` | qwen | ON: joining wherever the prefix cache... | [certified-restart-and-in-flight-joining](engine/serving/prefix-state-cache.md#certified-restart-and-in-flight-joining) |
| `STRIX_PREFIX_CACHE_FAIR_EVICT` | shared session | off (`0`, strict flag) | `1` selects fair retention (`PrefixCacheRetention::fair`) instead of LRU in `make_cache_owner()` (`src/session/prefix_cache.cpp`). |
| `STRIX_PREFIX_CACHE_INFLIGHT` | qwen | ON: joining wherever the prefix cache... | [certified-restart-and-in-flight-joining](engine/serving/prefix-state-cache.md#certified-restart-and-in-flight-joining) |
| `STRIX_PREFIX_CACHE_RETENTION` | qwen | ON on the qualified single tiled-MTP ... | [prefix-retention-policy](engine/serving/prefix-state-cache.md#prefix-retention-policy) |
| `STRIX_PREFIX_CACHE_STAGING_BYTES` | qwen | ON on the qualified single tiled-MTP ... | [certified-mtp-subset](engine/serving/prefix-state-cache.md#certified-mtp-subset) |
| `STRIX_PREFIX_FAIR_RECLAIM_IDLE` | qwen | ON on the qualified single tiled-MTP ... | [prefix-retention-policy](engine/serving/prefix-state-cache.md#prefix-retention-policy) |
| `STRIX_QRTX_PREFIX_CACHE` | qwen-rtx | ON | [qwen-rtx-prefix-cache](optimizations.md#qwen-rtx-prefix-cache) |
| `STRIX_QSA_CACHE_ONLY` | qwen | 1 | [qwen-qsa-cache-only](optimizations.md#qwen-qsa-cache-only) |
| `STRIX_PREFILL_FINAL_CONE` | qwen | 1 | [qwen-prefill-final-cone](optimizations.md#qwen-prefill-final-cone) |
| `STRIX_HOST_WAIT` | qwen | block | [host-wait-policy](optimizations.md#host-wait-policy) |
| `STRIX_SESSION_CACHE` | minimax | on (two-node serve route) | [mm-sessions](optimizations.md#mm-sessions) |

### Prefill (98)

| Toggle | Engine | Default | Details |
|---|---|---|---|
| `STRIX_DS41_ATTN_LIVE_CHUNKS` | deepseek | auto | [ds-attention](optimizations.md#ds-attention) |
| `STRIX_DS41_ENGRAM_F16_PF` | deepseek | on | [ds-engram-f16-pf](optimizations.md#ds-engram-f16-pf) |
| `STRIX_DS41_MOE_PREFILL` | deepseek | ON | [ds-moe7](optimizations.md#ds-moe7) |
| `STRIX_DS41_PREFILL_FINAL_KV` | deepseek | auto | [ds-prefill](optimizations.md#ds-prefill) |
| `STRIX_DS41_PREFILL_HC_COLLAPSE` | deepseek | on (with STRIX_DS41_PREFILL_HC_FUSE) | [ds-prefill-hc-collapse](optimizations.md#ds-prefill-hc-collapse) |
| `STRIX_DS41_PREFILL_HC_FUSE` | deepseek | on | [ds-prefill-hc-fuse](optimizations.md#ds-prefill-hc-fuse) |
| `STRIX_DS41_PREFILL_MOE_BAND` | deepseek | on | [ds-moe-v2](optimizations.md#ds-moe-v2) |
| `STRIX_DS41_PREFILL_MOE_V2` | deepseek | on | [ds-moe-v2](optimizations.md#ds-moe-v2) |
| `STRIX_DS41_PREFILL_MOE_V2_Q8` | deepseek | on | [ds-moe-v2](optimizations.md#ds-moe-v2) |
| `STRIX_DS41_PREFILL_O_A8_FUSED` | deepseek | on | [ds-o-a8-fused](optimizations.md#ds-o-a8-fused) |
| `STRIX_DS41_PREFILL_O_B_ONE` | deepseek | on | [ds-prefill-o-b-one](optimizations.md#ds-prefill-o-b-one) |
| `STRIX_DS41_PREFILL_O_LOW_A8_FUSED` | deepseek | on | [ds-prefill-o-low-a8](optimizations.md#ds-prefill-o-low-a8) |
| `STRIX_DS41_PREFILL_ROUTER_V2` | deepseek | on | [ds-router-v2](optimizations.md#ds-router-v2) |
| `STRIX_GLM_PF_ATTN_QWIN` | glm | auto | [glm-pf-attn-qwin](optimizations.md#glm-pf-attn-qwin) |
| `STRIX_GLM_PF_AUX_COMBINE` | glm | 1 | [glm-pf-aux-combine](optimizations.md#glm-pf-aux-combine) |
| `STRIX_GLM_PF_DENSE_FORM` | glm | automatic (0) | [glm-pf-dense-rows-v4](optimizations.md#glm-pf-dense-rows-v4) |
| `STRIX_GLM_PF_DENSE_ROWS` | glm | 4 | [glm-pf-dense-rows-v4](optimizations.md#glm-pf-dense-rows-v4) |
| `STRIX_GLM_PF_HC_EXPAND_BW` | glm | 1 | [glm-pf-hc-expand-bw](optimizations.md#glm-pf-hc-expand-bw) |
| `STRIX_GLM_PF_HC_FUSE` | glm | 1 | [glm-pf-hc-fuse](optimizations.md#glm-pf-hc-fuse) |
| `STRIX_GLM_PF_HC_HOIST` | glm | 1, 1 | [glm-pf-sumexp](optimizations.md#glm-pf-sumexp) |
| `STRIX_GLM_PF_IDX` | glm | 3 / 2 | [glm-pf-indexer-v2](optimizations.md#glm-pf-indexer-v2) |
| `STRIX_GLM_PF_IN_TOKEN` | glm | 1 | [glm-pf-in-token](optimizations.md#glm-pf-in-token) |
| `STRIX_GLM_PF_KDA_PACK` | glm | 0 | [glm-pf-kda-pack](optimizations.md#glm-pf-kda-pack) |
| `STRIX_GLM_PF_KDA_WMMA` | glm | on in FAST prefill (STRIX_GLM_PF_WMMA=1); off in exact mode | [glm-pf-kda-wmma](optimizations.md#glm-pf-kda-wmma) |
| `STRIX_GLM_PF_ROUTER_WMMA=1` | glm | off | Opt-in FAST `glm-pf-router-wmma-v1`: prefill router logits (288 x 4096) on the shared dense FP16 WMMA core, D::route unchanged. Gate vs exact passes (8K chat/code/json KL 0.0041 / 0.0003 / 0.0002) but there is no wall gain in the TP2 pair: the router runs during the hidden-state exchange (trace: fully overlapped by `copy_publish_kernel` / stream waits), so it stays off. Both ranks must agree. |
| `STRIX_GLM_PF_KV_TILE` | glm | off | [glm-pf-kv-tile](optimizations.md#glm-pf-kv-tile) |
| `STRIX_GLM_PF_MLA_WMMA` | glm | on in FAST prefill (STRIX_GLM_PF_WMMA=1); off in exact mode | [glm-pf-mla-wmma](optimizations.md#glm-pf-mla-wmma) |
| `STRIX_GLM_PF_MLA_OB16` | glm | on when the MLA WMMA out GEMM runs (same bits); 0 = FP32 o-bar | [glm-pf-mla-wmma](optimizations.md#glm-pf-mla-wmma) |
| `STRIX_GLM_PF_TOPK_OVERLAP` | glm | off; 1 = diagnostic: per FAST flash call, top-k list sizes vs union sizes of aligned row pairs / quads / octets (dense prefix and sparse rows), syncs the stream (not for timing), bits unchanged | [glm-pf-mla-wmma](optimizations.md#glm-pf-mla-wmma) |
| `STRIX_GLM_PF_MLA_GEMM_HEADS` | glm | on (exact and FAST; same bits); 0 = rows-then-head CTA order | [glm-pf-mla-gemm-heads](optimizations.md#glm-pf-mla-gemm-heads) |
| `STRIX_GLM_PF_KDA_SCAN` | glm | 6 | [glm-pf-kda-scan-v6](optimizations.md#glm-pf-kda-scan-v6) |
| `STRIX_GLM_PF_MIXNORM` | glm | 1 | [glm-pf-mixnorm](optimizations.md#glm-pf-mixnorm) |
| `STRIX_GLM_PF_MLA_GEMM` | glm | 3 (v3); 2 selects v2 | [glm-pf-mla-gemm-v2](optimizations.md#glm-pf-mla-gemm-v2) |
| `STRIX_GLM_PF_OBAR` | glm | 10 | [glm-pf-obar-v5](optimizations.md#glm-pf-obar-v5) |
| `STRIX_GLM_PF_PIPELINE` | glm | 2 / 1 | [prefill-pipeline-and-async-exchange-start](optimizations.md#prefill-pipeline-and-async-exchange-start) |
| `STRIX_GLM_PF_SCORES` | glm | 7 | [glm-pf-scores-v3](optimizations.md#glm-pf-scores-v3) |
| `STRIX_GLM_PF_SCRATCH` | glm | auto | [glm-pf-scratch](optimizations.md#glm-pf-scratch) |
| `STRIX_GLM_PF_SELECT` | glm | 3 / 2 | [glm-pf-indexer-v2](optimizations.md#glm-pf-indexer-v2) |
| `STRIX_GLM_PF_SEQPAR` | glm | auto | [glm-pf-seqpar](optimizations.md#glm-pf-seqpar) |
| `STRIX_GLM_PF_STAGED` | glm | 1 | [glm-pf-staged](optimizations.md#glm-pf-staged) |
| `STRIX_GLM_PF_SUMEXP` | glm | 1, 1 | [glm-pf-sumexp](optimizations.md#glm-pf-sumexp) |
| `STRIX_GLM_PF_WMMA` | glm | on in eligible FAST and TURBO bands | [glm-pf-wmma-x](optimizations.md#glm-pf-wmma-x) |
| `STRIX_GLM_PF_WMMA_LIVE_FRAG` | glm | 1 | [glm-pf-wmma-live-fragments](optimizations.md#glm-pf-wmma-live-fragments) |
| `STRIX_GLM_PF_WMMA_SHARED128` | glm | 1 | [glm-pf-wmma-shared128](optimizations.md#glm-pf-wmma-shared128) |
| `STRIX_HY4_PF_STORE_EPILOGUE` | hy4 | on | [hy4-pf-store-epilogue](optimizations.md#hy4-pf-store-epilogue) |
| `STRIX_INTPREFILL_DENSE_ROWS` | qwen | 512 | [qwen-intprefill-dense-rows](optimizations.md#qwen-intprefill-dense-rows) |
| `STRIX_MMX_PREFILL_GATHER_TOK` | minimax | 1 | [mm-pf-gather-tok](optimizations.md#mm-pf-gather-tok) |
| `STRIX_MMX_PREFILL_MTFIT` | minimax | 1 | [mm-pf-mtfit](optimizations.md#mm-pf-mtfit) |
| `STRIX_MMX_PREFILL_PIPE` | minimax | 1 | [mm-pf-moe-pipe](optimizations.md#mm-pf-moe-pipe) |
| `STRIX_MMX_PREFILL_TAIL_STREAM` | minimax | 1 | [mm-pf-tail-stream](optimizations.md#mm-pf-tail-stream) |
| `STRIX_MMX_PREFILL_PIPE_TAIL` | minimax | 1 | [mm-pf-pipe-tail](optimizations.md#mm-pf-pipe-tail) |
| `STRIX_MM_PFX` | minimax | on | [mm-rank-pfx](optimizations.md#mm-rank-pfx) |
| `STRIX_MM_W4A4_CACHE_LAYERS=N` / `auto` | minimax | 0 (off) | Opt-in, same bits as the uncached W4A4 pass. With `STRIX_MOE_EXPERT_GEMM=w4a4`, keeps the encoded 4-bit codes of up to N A4 layers resident (routed + shared bank, `exl3_rot::Pass` slots, primed at load in ascending layer order), so those layers never run `moe-w4a4-encode` again on any prompt or turn. MiniMax per rank: about 1.83 GB per layer. `auto` takes as many as fit; N is capped the same way: at most (free device memory - reserve) / bytes per layer. On an allocation failure every slot is freed and the pass keeps the one layer scratch. The load log line `w4a4 code cache` reports requested / resident / reason. Not measured on a device yet. |
| `STRIX_MM_W4A4_CACHE_RESERVE` | minimax | max(device/8, 4 GiB) | Bytes kept free after the `STRIX_MM_W4A4_CACHE_LAYERS` slots (K/M/G/T suffixes). |
| `STRIX_MM_PFX_CHUNK` | minimax | 4194304 | [mm-pfx-chunk](optimizations.md#mm-pfx-chunk) |
| `STRIX_MM_PFX_JOINED` | minimax | 1 | [mm-pfx-joined](optimizations.md#mm-pfx-joined) |
| `STRIX_MM_PF_ASYNC_START` | minimax | ON | [minimax-grouped-prefill.md](minimax-grouped-prefill.md) |
| `STRIX_MM_PF_ATTEND4` | minimax | 1 | [mm-pf-attend4](optimizations.md#mm-pf-attend4) |
| `STRIX_MM_PF_DENSE_O` | minimax | 1 | [mm-pf-dense-o](optimizations.md#mm-pf-dense-o) |
| `STRIX_MM_PF_DENSE_QKV` | minimax | 1 | [mm-pf-dense-qkv](optimizations.md#mm-pf-dense-qkv) |
| `STRIX_MM_PF_IDX_ROWS` | minimax | 64 | [mm-pf-idx-rows](optimizations.md#mm-pf-idx-rows) |
| `STRIX_MM_PF_IDX_TILE` | minimax | 1 | [mm-pf-idx-tile](optimizations.md#mm-pf-idx-tile) |
| `STRIX_MM_PF_INTERLEAVE` | minimax | XFER on, PFX loaded, interleave on | [mm-routes](optimizations.md#mm-routes) |
| `STRIX_MM_PF_KV_TILE` | minimax | auto | [mm-pf-kv-tile](optimizations.md#mm-pf-kv-tile) |
| `STRIX_MM_PF_LATE_SRC_FENCE` | minimax | ON | [minimax-grouped-prefill.md](minimax-grouped-prefill.md) |
| `STRIX_MM_PF_MSA_BATCH` | minimax | 1 | [mm-pf-msa-batch](optimizations.md#mm-pf-msa-batch) |
| `STRIX_MM_FAST_PREFILL=1` | minimax | off | Opt-in. Profile `mm-fast-pf-v2` (governed rows `src/minimax/engine/mm_profile_table.hpp`, shared bundle rules `include/strix/fast_profile.hpp`): `STRIX_MM_PF_MSA_FLASH=1` on layers 40-59 = `msa-flash-bf16-l40-v1` plus `STRIX_MM_PF_ROUTER_WMMA=1` on layers 40-59 = `mm-pf-router-wmma-v1` (v2), EXL3 MoE base only (not selected with `STRIX_MMX_MODEL_FORMAT=fast_i4` or `STRIX_MOE_EXPERT_GEMM=w4a4`); a set member wins, `0` beats the bundle; on those I4 bases an explicit `STRIX_MM_PF_MSA_FLASH_LAYERS` is an explicit request for the flash member (admitted, ungated in that combination; the router member stays EXL3-only). Both ranks must agree; active policies enter the session-cache identity. Changes logits. The following measurements are for `mm-fast-pf-v1` (MSA flash layers 40-59, router WMMA OFF), not v2; v2 complete-bundle qualification is not established here. Device (EXL3 pair, unchanged gate KL <= 0.02, top-1 >= 93 %, dNLL <= 0.01, 256 rows per prompt): 8K PASS (KL 0.0012), 32K PASS (two prompts, KL 0.0029); TTFT with the defaults 8K 12.47 -> 11.92 s, 32K 50.91 -> 48.06 s. `STRIX_MM_PF_MSA_FLASH_LAYERS=30-59` (`msa-flash-bf16-l30-v1`) passes at 8K (KL 0.0076, 11.41 s) but fails at 32K (dNLL +0.012 / +0.016): prompts of at most 8K tokens only, never selected by the bundle. |
| `STRIX_MM_PF_ROUTER_WMMA` | minimax | on in `STRIX_MM_FAST_PREFILL=1` (`mm-fast-pf-v2`); off otherwise | FAST `mm-pf-router-wmma-v1`: the prefill router product (128 x 6144) of the MoE layers in `STRIX_MM_PF_ROUTER_WMMA_LAYERS` (default 40-59) on the shared dense FP16 WMMA core (`src/core/f16_dense_tall.hpp`, guarded store; rows with a non-finite sum get the exact chain); sigmoid, bias and selection unchanged. Gate vs exact (EXL3 pair, 256 rows per prompt): 8K KL 0.0020, top-1 99.0 %; 32K KL 0.0029 / 0.0035. Layers 20-59 (KL 0.084) and 0-59 (KL 0.58) fail. Kernel trace 8K: router -27 ms per rank (exposed). `0` opts out; both ranks must agree. |
| `STRIX_MM_PF_ROUTER_WMMA_LAYERS` | minimax | 40-59 | Layer set of the FAST router product (read only while it runs; part of the cache identity). |
| `STRIX_F16_MATRIX_FORM` | glm, minimax | auto | Launch form of the guarded matrix product of the shared dense FP16 core (`plan`, `narrow4`, `wide16`); `auto` = the adapter's choice (MiniMax router: `narrow4` up to 1,536 rows, `wide16` above; GLM router: `narrow4`). Diagnostics only. |
| `STRIX_MM_PF_MSA_FLASH` | minimax | 0 | FAST MSA flash attention (1 one-term, 2 two-term BF16), governed row of the FAST prefill profile; [mm-pf-msa-flash](optimizations.md) |
| `STRIX_MM_PF_MSA_REWORK` | minimax | 5 | [mm-pf-msa-rework](optimizations.md#mm-pf-msa-rework) |
| `STRIX_MM_PF_MSA_SCRATCH_MB` | minimax | 1152 | [mm-pf-msa-scratch](optimizations.md#mm-pf-msa-scratch) |
| `STRIX_MM_PF_ROUTER_BATCH` | minimax | 1 | [mm-pf-router-batch](optimizations.md#mm-pf-router-batch) |
| `STRIX_MM_PF_ROUTER_ROWS` | minimax | 32 | [mm-pf-router-v2](optimizations.md#mm-pf-router-v2) |
| `STRIX_MM_PF_TABLE_RING` | minimax | 1 in strix-minimax-rank; 0 in strix-m... | [mm-pf-table-ring](optimizations.md#mm-pf-table-ring) |
| `STRIX_MM_PF_TX_UNCACHED` | minimax | 1 | [mm-pf-tx-uncached](optimizations.md#mm-pf-tx-uncached) |
| `STRIX_PF_P1` | minimax | ON (1) | [mm-pf-moe-pipe](optimizations.md#mm-pf-moe-pipe) |
| `STRIX_PREFILL_HC_OUTPUT_WMMA` | qwen | ON | [bit-changing-prefill-options](optimizations.md#bit-changing-prefill-options) |
| `STRIX_PREFILL_INDEX_PROJ_WMMA` | qwen | OFF; opt in with STRIX_PREFILL_INDEX_... | [bit-changing-prefill-options](optimizations.md#bit-changing-prefill-options) |
| `STRIX_PREFILL_INDEX_SCORE_WMMA` | qwen | OFF; opt in with STRIX_PREFILL_INDEX_... | [engine/prefill/index-score-wmma.md](engine/prefill/index-score-wmma.md) |
| `STRIX_PREFILL_MOE_MERGE_VEC` | qwen | 1 | [qwen-prefill-moe-merge-vec](optimizations.md#qwen-prefill-moe-merge-vec) |
| `STRIX_PREFILL_PIPE` | qwen | 255 | [qwen-prefill-pipe](optimizations.md#qwen-prefill-pipe) |
| `STRIX_PREFILL_PLE_BATCH` | qwen | 1 | [qwen-ple-batch](optimizations.md#qwen-ple-batch) |
| `STRIX_PREFILL_ROUTER_SELECT` | qwen | ON | [qwen-router](optimizations.md#qwen-router) |
| `STRIX_QPF2K_COMPACT_IMAGES` | qwen | ON for eligible full-T score-ring owners | [exact-compact-indexed-key-attention-output](optimizations.md#exact-compact-indexed-key-attention-output) |
| `STRIX_QPF2K_DEFAULTS` | qwen | ON | [qwen-defaults](optimizations.md#qwen-defaults) |
| `STRIX_QPF2K_DENSE` | qwen | 1 | [qwen-dense](optimizations.md#qwen-dense) |
| `STRIX_QPF2K_EARLY_SETUP` | qwen | ON for eligible fresh plain-command f... | [early-tiled-prefill-geometry-setup](optimizations.md#early-tiled-prefill-geometry-setup) |
| `STRIX_QPF2K_GDN` | qwen | 1 | [qwen-gdn](optimizations.md#qwen-gdn) |
| `STRIX_QPF2K_GDN_CHUNK16` | qwen | auto | [qwen-gdn-chunk16](optimizations.md#qwen-gdn-chunk16) |
| `STRIX_QPF2K_GDN_COOP_LAUNCH` | qwen | 0 | [qwen-gdn](optimizations.md#qwen-gdn) |
| `STRIX_QPF2K_GDN_GATES_BATCH` | qwen | 1 | [qwen-gdn](optimizations.md#qwen-gdn) |
| `STRIX_QPF2K_GDN_PARTS` | qwen | opt-in (bit 128 off; normal mask 55) | [qwen-gdn-witness](optimizations.md#qwen-gdn-witness) |
| `STRIX_QPF2K_HC` | qwen | 1 | [qwen-hc](optimizations.md#qwen-hc) |
| `STRIX_QPF2K_HC_LOWBAND` | qwen | ON (3) through decoder qpf2k defaults | [hc-low-band-layout](optimizations.md#hc-low-band-layout) |
| `STRIX_QPF2K_HC_MASK` | qwen | 14 | [qwen-hc](optimizations.md#qwen-hc) |
| `STRIX_QPF2K_HC_OUTPUT3` | qwen | 1 | [qwen-hc](optimizations.md#qwen-hc) |
| `STRIX_QPF2K_HC_OUTPUT3_BAND` | qwen | 16 | [qwen-hc](optimizations.md#qwen-hc) |
| `STRIX_QPF2K_HC_RECOMPUTE_NORM` | qwen | ON with the WMMA HC output (auto); =1 ... | [hc-normalized-recompute](optimizations.md#hc-normalized-recompute) |
| `STRIX_QPF2K_HC_LOW32` | qwen | 0 (out16 projection skips the unread FP32 low tail); =1 keeps the store | [hc-normalized-recompute](optimizations.md#hc-normalized-recompute) |
| `STRIX_QPF2K_HC_UPCOPY` | qwen | auto with HC output v3 | [qwen-hc](optimizations.md#qwen-hc) |
| `STRIX_QPF2K_INDEX_BATCH` | qwen | ON | [exact-indexer-projection-batching](optimizations.md#exact-indexer-projection-batching) |
| `STRIX_QPF2K_MOE_DA16` | qwen | 1 | [qwen-moe](optimizations.md#qwen-moe) |
| `STRIX_QPF2K_MOE_DIRECT_B` | qwen | OFF; explicit candidate only | [qwen-moe-compressed-planes](optimizations.md#qwen-moe-compressed-planes) |
| `STRIX_QPF2K_MOE_H_FP16` | qwen | OFF; FAST candidate (FP16 SwiGLU h with tile exponents) | [moe-swiglu-h](engine/prefill/moe-swiglu-h.md) |
| `STRIX_QPF2K_MOE_HDR` | qwen | 1 | [qwen-moe-header-reuse](optimizations.md#qwen-moe-header-reuse) |
| `STRIX_QPF2K_MOE_MC` | qwen | 1 (mode 1; mode 2 needs an explicit v... | [qwen-moe-merge-commit](optimizations.md#qwen-moe-merge-commit) |
| `STRIX_QPF2K_MOE_ROUTE` | qwen | 14 | [qwen-moe](optimizations.md#qwen-moe) |
| `STRIX_QPF2K_MOE_XOR64` | qwen | 1 | [qwen-moe-xor-rows](optimizations.md#qwen-moe-xor-rows) |
| `STRIX_QPF2K_MOE_DA16_ISSUE` | qwen | auto | [qwen-moe-da16-issue](optimizations.md#qwen-moe-da16-issue) |
| `STRIX_QPF2K_QSA` | qwen | 1 | [qwen-qsa](optimizations.md#qwen-qsa) |
| `STRIX_QPF2K_QSA_MASK` | qwen | 0x2257 | [qwen-qsa](optimizations.md#qwen-qsa) |
| `STRIX_QPF2K_SCHED` | qwen | 14 | [qwen-schedule](optimizations.md#qwen-schedule) |
| `STRIX_QPF2K_SCORE_ROWS` | qwen | auto (32 rows above 4096 blocks, 16 o... | [qwen-qsa-score-rows](optimizations.md#qwen-qsa-score-rows) |
| `STRIX_QPF2K_SHARED_PRE` | qwen | 1 | [qwen-shared-pre](optimizations.md#qwen-shared-pre) |
| `STRIX_QPF2K_GLU_PAIR` | qwen | 1 | [qwen-glu-pair](optimizations.md#qwen-glu-pair) |
| `STRIX_QPF2K_T16K` | qwen | ON from 32768 prompt tokens | [automatic-t16384-prefill](optimizations.md#automatic-t16384-prefill) |
| `STRIX_QPF2K_WMMA_PIN` | qwen | 1 | [qwen-dense](optimizations.md#qwen-dense) |
| `STRIX_SERVE_PREFILL` | qwen | ON: admitted T8192; configured prefix... | [default-prompt-prefill](engine/serving/serving.md#default-prompt-prefill) |
| `STRIX_SERVE_ROUTE` | qwen | ON: server tile and prefill arithmetic from the single-request route rule; `0` restores T8192 with the resolved arithmetic | [default-prompt-prefill](engine/serving/serving.md#default-prompt-prefill) |
| `STRIX_SERVE_PREFILL_ORG` | qwen | ON: an admitted server owner takes the prefill organization of the single-request route (row-loop, attention stage, table and expert header/merge batching); `0` keeps the startup items only | [default-prompt-prefill](engine/serving/serving.md#default-prompt-prefill) |
| `STRIX_SERVE_PREFILL_GROUP` | deepseek (pair), inkling2-mini (HIP server) | auto | several waiting prompts admitted together share one device prefill pass (inkling2-mini: whole prompts of up to one chunk, EXACT BF16 rows, up to eight chunks of rows per group, one pass per chunk while no lane decodes); `0` = one pass per prompt; `STRIX_SERVE_PREFILL_GROUP_MEMBERS` (2..64) caps a group; [DeepSeek page](models/deepseek-v4.1/README.md) |
| `STRIX_RESIDUAL_CONTROLLER_FUSED` | inkling2-mini (HIP) | on | decode, verify and cohort rows of 1..16 run each low-rank controller as the shared fused controller (a down launch and a gate launch, same bits as the launches); `0` keeps the launches at every row count |
| `STRIX_INK_PREPARED_ROUND_FOLD` | inkling2-mini (HIP) | on in every profile | the prepared attention stage folds its plain BF16 rounds into their producers (same bits, fewer launches); `0` keeps the separate rounds. The CUDA route declines it at run time |
| `STRIX_INKLING_HIP_TIGHT_GROUP` | inkling2-mini (HIP) | on | the decode attention projections run as one wide group (same bits as the narrower groups, fewer launches per visit); `0` keeps the narrower groups |
| `STRIX_INKLING_VERIFY16` | inkling2-mini | off | `1` raises the verify limit from 8 to 16 rows for a drafter wider than 8; both served drafters propose at most 8 rows, so today it only reserves memory (RTX receipt: no gain, ids equal) |
| `STRIX_MTP_DEFER_PRIME` | qwen (HIP, MTP) | on | the last prompt block's MTP predictor rows run after the first token, before the first draft (same ids); `0` keeps them inside the prompt |
| `STRIX_SERVE_T16K` | qwen | ON: T16384 owner when the context admits a 32,768-token request and every resident slot fits; `0` keeps T8192 | [default-prompt-prefill](engine/serving/serving.md#default-prompt-prefill) |
| `STRIX_SERVE_FP16_MTP` | qwen | ON: explicit-sidecar MTP servers keep the automatic FP16 prefill arithmetic with the unqualified fast options off; `0` declines it | [default-prompt-prefill](engine/serving/serving.md#default-prompt-prefill) |
| `STRIX_QRTX_PLE_A8` | qwen-rtx | off (opt-in under `--profile fast`, FAST gate pending) | [qwen-rtx-ple-a8](optimizations.md#qwen-rtx-ple-a8) |

### Decode, MTP and DSpark (27)

| Toggle | Engine | Default | Details |
|---|---|---|---|
| `STRIX_BATCH_TOOL_DRAFT` | qwen | ON (batched decoding) | [qwen-tool-draft](optimizations.md#qwen-tool-draft) |
| `STRIX_DECODE_ATTN_ROW_SHARE` | qwen (27B HIP) | 1 | [qwen27-hip-decode-attn-row-share](optimizations.md#qwen27-hip-decode-attn-row-share) |
| `STRIX_DECODE_ATTN_ROW_SHARE` | qwen (27B CUDA) | 1 | [qwen27-cuda-decode-attn-row-share](optimizations.md#qwen27-cuda-decode-attn-row-share) |
| `STRIX_DECODE_FUSE` | qwen (27B HIP) | 1 | [qwen27-hip-decode-step](optimizations.md#qwen27-hip-decode-step) |
| `STRIX_DS41_DECODE_PREFETCH` | deepseek | auto | [ds-prefetch](optimizations.md#ds-prefetch) |
| `STRIX_DS41_DEFER_DECODER` | deepseek | on | [ds-defer-decoder](optimizations.md#ds-defer-decoder) |
| `STRIX_DS41_DSPARK_CALIB` | deepseek | auto | [ds-warm](optimizations.md#ds-warm) |
| `STRIX_DS41_R1FUSE_ROUTES` | deepseek | on | [ds-exact-decode-launches](optimizations.md#ds-exact-decode-launches) |
| `STRIX_GLM_R1B_DENSE` | glm | 7 | [glm-r1b-dense-auto](optimizations.md#glm-r1b-dense-auto) |
| `STRIX_GLM_R1B_HC` | glm | 4 | [glm-r1b-hc-v4](optimizations.md#glm-r1b-hc-v4) |
| `STRIX_GLM_SPEC_KDA_TREE` | glm | on (Xfer verify exchange, KDA tree 2,... | [glm-mtp-spec](optimizations.md#glm-mtp-spec) |
| `STRIX_HY4_ROWS_EXPERT_UNION` | hy4 | on | [hy4-rows-expert-union](optimizations.md#hy4-rows-expert-union) |
| `STRIX_MM_ATTEND4_DECODE` | minimax | 1 | [mm-attend4-decode](optimizations.md#mm-attend4-decode) |
| `STRIX_MM_DRAFT_LIN` | minimax | opt | [mm-draft-lin](optimizations.md#mm-draft-lin) |
| `STRIX_MM_DSPARK_ATTN` | minimax | 2 | [mm-dspark-attn](optimizations.md#mm-dspark-attn) |
| `STRIX_MM_SERVE_DSPARK` | minimax | auto | [mm-serve-dspark](optimizations.md#mm-serve-dspark) |
| `STRIX_MM_SERVE_DSPARK_STAGE` | minimax | 1 | [mm-serve-dspark-stage](optimizations.md#mm-serve-dspark-stage) |
| `STRIX_MOE_R1_GLUE_FUSE` | qwen | 1 (eager plain one-row decode) | [qwen-plain-decode-step](optimizations.md#qwen-plain-decode-step) |
| `STRIX_MOE_R1_TAIL_FOLD` | qwen | 1 (eager plain one-row decode, with `STRIX_MOE_R1_GLUE_FUSE`) | [qwen-plain-decode-step](optimizations.md#qwen-plain-decode-step) |
| `STRIX_QSA_DECODE_ATTN_V2` | qwen | 1 (eager plain one-row decode) | [qwen-plain-decode-step](optimizations.md#qwen-plain-decode-step) |
| `STRIX_QSA_DECODE_FUSED_MAXIMA` | qwen | 1 (eager plain one-row decode) | [qwen-plain-decode-step](optimizations.md#qwen-plain-decode-step) |
| `STRIX_QSA_DECODE_POOL` | qwen | 1 (plain append-only serial decode) | [qwen-qsa-decode-pool](optimizations.md#qwen-qsa-decode-pool) |
| `STRIX_QSA_DECODE_SELECT` | qwen | 1 | [qwen-qsa-decode-select](optimizations.md#qwen-qsa-decode-select) |
| `STRIX_QSA_DECODE_VALUE_V2` | qwen | 1 (eager plain one-row decode) | [qwen-plain-decode-step](optimizations.md#qwen-plain-decode-step) |
| `STRIX_QWEN_DECODE_FUSE` | qwen | ON (code default; STRIX_QWEN_DECODE_FUSE=0 restores the three-launch sequence) | [qwen-decode-fuse](optimizations.md#qwen-decode-fuse) |
| `STRIX_QWEN_YARN_MTP` | qwen | table-backed QSA MTP pool and rolling... | [qwen-yarn-mtp](optimizations.md#qwen-yarn-mtp) |
| `STRIX_SCL` | shared | off | [scl-selective-contrastive-lookahead-quality-option](optimizations.md#scl-selective-contrastive-lookahead-quality-option) |
| `STRIX_TOOL_DRAFT_PREFIX_GATE` | qwen | ON (batched decoding) | [qwen-tool-draft](optimizations.md#qwen-tool-draft) |
| `STRIX_QRTX_COMMIT_ASYNC` | qwen-rtx | off | [qwen-rtx-commit-async](optimizations.md#qwen-rtx-commit-async) |
| `STRIX_DISPATCH_KEEPALIVE_US` | deepseek, qwen HIP plain C1 request (any HIP engine whose step arms `strix/device/hip_dispatch_keepalive.hpp` or the SDK-free `strix/device/dispatch_keepalive_owner.hpp`) | 40 | While a step the host enqueued ahead is in flight, a host thread launches one empty workgroup on a private stream every N us: the dependent dispatch after a kernel longer than about 50 us then starts at the dispatch floor instead of 4.5-9 us later (gfx1151 no-model bench: 6.1 -> 1.6 us per wait). Scheduling only, same bits. `=0` off, `=N` period in us (1..1000). Per-regime lever: an engine arms it only on routes where it measured a win; the value decides on those routes. Qwen (gfx1151 Q4_K C1 256 tokens, ABBA, same ids): plain request on in every profile (EXACT -0.94, FAST -1.36, TURBO -1.50 ms/token); not armed on MTP CLI (neutral) or served cohort steps (C1 -8 %, C4 -2.6 % when armed). Qwen prints `qwen dispatch keepalive: ...` per plain request. |

### Pair transport (25)

| Toggle | Engine | Default | Details |
|---|---|---|---|
| `STRIX_DIST_ASYNC_START` | glm | 2 / 1 | [prefill-pipeline-and-async-exchange-start](optimizations.md#prefill-pipeline-and-async-exchange-start) |
| `STRIX_DIST_GPU_PREFLIGHT_MS` | pair transport | `0` (range `0..60000` ms) | `0` skips hot-path ConfigFS `gpu_direct` re-reads after setup (re-verifies on ioctl error or recovery); `> 0` opts into periodic ConfigFS re-checks every N ms (`src/dist_gpu_direct_setup.cpp`). |
| `STRIX_DIST_ROUTE` | pair transport | `table` | Size-router mode for device exchanges: `table` (measured default), `gpu_table` (lockstep GPU-direct routes), `gpu`, `host`, `auto`, `auto_loaded`, or an explicit table string ([transport-routing.md](coord/transport-routing.md)). |
| `STRIX_DIST_ROUTE_HOST_MAX_BYTES` | pair transport | `65536` (range `0..1048576`) | Upper bound of the small-message host band when `STRIX_DIST_ROUTE=table` and host streams exist; `0` routes decode messages `<= 64 KiB` straight to GPU-direct (`include/strix/dist/transport_spec.hpp`). |
| `STRIX_DIST_ROUTE_LARGE` | pair transport | `host` (`host\|gpu\|mix`) | Large-message (`> 1 MiB`) path when `STRIX_DIST_ROUTE=table` and host streams exist: `host` (host up to `max_bytes`, mix beyond), `gpu` (all rings GPU-direct), or `mix` (35% host + all rings) (`include/strix/dist/transport_spec.hpp`). |
| `STRIX_DIST_CRC_DEFER` | deepseek | auto | [ds-ready](optimizations.md#ds-ready) |
| `STRIX_DIST_CRC_PARALLEL` | deepseek, glm, minimax | auto | [ds-ready](optimizations.md#ds-ready) |
| `STRIX_DIST_HOST_CHUNK_BYTES` | deepseek, glm, minimax | auto | [ds-ready](optimizations.md#ds-ready) |
| `STRIX_DIST_HOST_CRC_OVERLAP` | deepseek, glm, minimax | auto | [ds-ready](optimizations.md#ds-ready) |
| `STRIX_DIST_STAGED_READY_BYTES` | deepseek | auto | [ds-ready](optimizations.md#ds-ready) |
| `STRIX_DIST_STAGING` | deepseek | auto | [ds-transport](optimizations.md#ds-transport) |
| `STRIX_DIST_USB4_EAGER` | deepseek | auto | [ds-transport](optimizations.md#ds-transport) |
| `STRIX_XPORT_DECODE_EAGER` | deepseek (decode Channel; any engine whose decode Channel binds `xport/decode_eager.hpp`) | on | Decode Channel frames (up to the Channel capacity, transport cap 1 MiB) move on the USB4 transport's eager loop instead of its stream threads; exact (same bytes and order). `=0` restores the 64 KiB limit; `STRIX_DIST_USB4_EAGER=0` still turns every eager move off. |
| `STRIX_DS41_CE_PACING` | deepseek-rtx | ON | [rtx-ce-pacing](optimizations.md#rtx-ce-pacing) |
| `STRIX_DS41_ENGRAM_TP` | deepseek | on for steps of up to 8 rows | [ds-engram-tp](optimizations.md#ds-engram-tp) |
| `STRIX_DS41_ENGRAM_FROM_LEAD` | deepseek | on | [ds-engram-tp](optimizations.md#ds-engram-tp) |
| `STRIX_DS41_ENGRAM_READY` | deepseek | on | [ds-engram-tp](optimizations.md#ds-engram-tp) |
| `STRIX_DS41_EXPERT_TP` | deepseek | ON | [ds-core](optimizations.md#ds-core) |
| `STRIX_DS41_F16_PAIR` | deepseek | ON | [ds-core](optimizations.md#ds-core) |
| `STRIX_DS41_TP_DOWN` | deepseek | ON | [ds-core](optimizations.md#ds-core) |
| `STRIX_DS41_TRELLIS_QAKV_PAIR` | deepseek | auto | [ds-trellis](optimizations.md#ds-trellis) |
| `STRIX_DS41_WB_STREAM` | deepseek-rtx | ON | [rtx-wb-stream](optimizations.md#rtx-wb-stream) |
| `STRIX_GLM_MTP_SPEC` | glm | on (Xfer verify exchange, KDA tree 2,... | [glm-mtp-spec](optimizations.md#glm-mtp-spec) |
| `STRIX_GLM_SPEC_XCH` | glm | on (Xfer verify exchange, KDA tree 2,... | [glm-mtp-spec](optimizations.md#glm-mtp-spec) |
| `STRIX_SPEC_ARBITER` | glm | on (shared Arbiter chooses plain / MTP chain / prompt lookup per cycle; tokens unchanged; `=0` = MTP chain alone) | [glm-mtp-spec](optimizations.md#glm-mtp-spec) |
| `STRIX_HTTP_EAGER_SLOTS` | qwen | AUTO capacity; every slot built at start (0);... | [batched-decoding](engine/serving/serving.md#batched-decoding) |
| `STRIX_MMX_LINEAR_V11` | minimax | 1 | [mm-linear-v11](optimizations.md#mm-linear-v11) |
| `STRIX_MMX_PREFILL_PIPE_PAIR` | minimax | auto | [mm-pf-pipe-pair](optimizations.md#mm-pf-pipe-pair) |
| `STRIX_MMX_PF_LDS_INPUT` | minimax | 1 | [mm-pf-lds-input](optimizations.md#mm-pf-lds-input) |
| `STRIX_MM_XFER` | minimax | XFER on, PFX loaded, interleave on | [mm-routes](optimizations.md#mm-routes) |
| `STRIX_MTP_JOINT_PLAN` | qwen | calibrated-c3 when STRIX_MTP_BATCH_JOINT=1 | [joint-plan-rule](engine/scheduling/joint-serving-windows.md#joint-plan-rule) |
| `STRIX_MTP_JOINT_RULE_FILE` | qwen | calibrated-c3 when STRIX_MTP_BATCH_JOINT=1 | [joint-plan-rule](engine/scheduling/joint-serving-windows.md#joint-plan-rule) |
| `STRIX_MTP_PRIME_BATCH` | qwen | 64 rows (clamped to 8..128; 8 restores original batches) | [qwen-mtp-prime-rows](optimizations.md#qwen-mtp-prime-rows) |
| `STRIX_MTP_PRIME_PROJ_ROWS` | qwen | 4 output rows per wave (1: one row per wave) | [qwen-mtp-prime-rows](optimizations.md#qwen-mtp-prime-rows) |
| `STRIX_MTP_PRIME_ROWS` | qwen | ON (STRIX_MTP_PRIME_ROWS=0: disable) | [qwen-mtp-prime-rows](optimizations.md#qwen-mtp-prime-rows) |
| `STRIX_MTP_PRIME_TAIL_STASH` | qwen | 1: a tail unit that finishes while the predictor rows of a single-pass block (the prompt's only block-owner unit) still run defers its own rows behind them (same rows, tokens and order; hides the single-pass T16K priming chain under every tail). A block-owner unit never defers. 2: also behind the last block of a multi-block prompt (no device receipt). 0: wait at the first tail | [qwen-prefill-pipe](optimizations.md#qwen-prefill-pipe) |
| `STRIX_QSA_MTP_POOL` | qwen | 1 (eligible native MTP CLI, HTTP serv... | [qwen-qsa-mtp-pool](optimizations.md#qwen-qsa-mtp-pool) |

### Exact vs FAST (10)

| Toggle | Engine | Default | Details |
|---|---|---|---|
| `STRIX_DS41_COMPRESS_FAST` | deepseek | on | [ds-exact-decode-launches](optimizations.md#ds-exact-decode-launches) |
| `STRIX_DS41_FAST_MOE_DOWN_ROWS` | deepseek | 32 (with STRIX_DS41_FAST_MOE=1) | [ds-fast-moe-down-rows](optimizations.md#ds-fast-moe-down-rows) |
| `STRIX_DS41_FAST_MOE_ORDER` | deepseek | on (with STRIX_DS41_FAST_MOE=1) | [ds-fast-moe-order](optimizations.md#ds-fast-moe-order) |
| `STRIX_DS41_ROUTES_FAST` | deepseek | ON | [ds-core](optimizations.md#ds-core) |
| `STRIX_GLM_PF_EXACTMOE_V` | glm | auto | [glm-pf-exact-moe-auto](optimizations.md#glm-pf-exact-moe-auto) |
| `STRIX_GLM_PF_EXACT_X` | glm | auto | [glm-pf-exact-x](optimizations.md#glm-pf-exact-x) |
| `STRIX_QPF2K_MOE_ROUTE_BF16` | qwen | OFF | [qwen-moe-route-bf16](optimizations.md#qwen-moe-route-bf16) |
| `STRIX_QRTX_EXPERT_TURBO_ROWS` | qwen-rtx | 512 under `--profile turbo` only (`off` = int8 in every MoE call) | [qwen-rtx-turbo-experts](optimizations.md#qwen-rtx-turbo-experts) |
| `STRIX_QSA_DECODE_POOL_BF16` | qwen | 1 (plain append-only serial decode un... | [qwen-qsa-decode-pool](optimizations.md#qwen-qsa-decode-pool) |
| `STRIX_QWEN_ROUTER_BF16` | qwen | ON under the exact defaults, except Flash Next (hidden 2560) and prompts >= 262,143 rows, where =1 opts in (opt-out: STRIX_QWEN_ROUTER_BF16=0) | [qwen-exact-bf16-router-weights](optimizations.md#qwen-exact-bf16-router-weights) |

### Kernel paths (125)

| Toggle | Engine | Default | Details |
|---|---|---|---|
| `STRIX_BASELINE` | qwen | fast path | [qwen-tiled](optimizations.md#qwen-tiled) |
| `STRIX_BATCH_CANCEL_POINTS` | qwen | 250 ms; 2 layers; 2048 rows; 2048 row... | [batched-decoding](engine/serving/serving.md#batched-decoding) |
| `STRIX_BATCH_NEST_ROWS` | qwen | 250 ms; 2 layers; 2048 rows; 2048 row... | [batched-decoding](engine/serving/serving.md#batched-decoding) |
| `STRIX_BATCH_SERVICE_LOOKAHEAD` | qwen | 250 ms; 2 layers; 2048 rows; 2048 row... | [batched-decoding](engine/serving/serving.md#batched-decoding) |
| `STRIX_BATCH_SERVICE_MS` | qwen | 250 ms; 2 layers; 2048 rows; 2048 row... | [batched-decoding](engine/serving/serving.md#batched-decoding) |
| `STRIX_BATCH_SHORT_FIRST_ROWS` | qwen | 250 ms; 2 layers; 2048 rows; 2048 row... | [batched-decoding](engine/serving/serving.md#batched-decoding) |
| `STRIX_DISPATCH_FUSE` | qwen | 1 | [qwen-dispatch-fuse](optimizations.md#qwen-dispatch-fuse) |
| `STRIX_DS41_ATTN_LDS_SWIZZLE` | deepseek | on | [ds-attn-swizzle](optimizations.md#ds-attn-swizzle) |
| `STRIX_DS41_ATTN_LEAN` | deepseek | 3 | [ds-attn-lean](optimizations.md#ds-attn-lean) |
| `STRIX_DS41_ATTN_SEG_HPW` | deepseek | auto | [ds-index](optimizations.md#ds-index) |
| `STRIX_DS41_ATTN_TILE_F16` | deepseek | auto | [ds-attention](optimizations.md#ds-attention) |
| `STRIX_DS41_ATTN_WAVE_CAP` | deepseek | on | [ds-attn-wave-cap](optimizations.md#ds-attn-wave-cap) |
| `STRIX_DS41_ATTN_WINDOW_FOLD` | deepseek | auto | [ds-attention](optimizations.md#ds-attention) |
| `STRIX_DS41_BASELINE` | deepseek | fast path | [ds-packs](optimizations.md#ds-packs) |
| `STRIX_DS41_BATCH_PREFETCH` | deepseek | auto | [ds-prefetch](optimizations.md#ds-prefetch) |
| `STRIX_DS41_BATCH_SEGMENTS` | deepseek | ON | [ds-core](optimizations.md#ds-core) |
| `STRIX_DS41_BATCH_SHARED` | deepseek | auto | [ds-overlap](optimizations.md#ds-overlap) |
| `STRIX_DS41_CB4` | deepseek | auto | [ds-packs](optimizations.md#ds-packs) |
| `STRIX_DS41_DENSE_SELECT` | deepseek | auto | [ds-dense](optimizations.md#ds-dense) |
| `STRIX_DS41_ENGRAM_LOOKAHEAD` | deepseek | on | [ds-engram-lookahead](optimizations.md#ds-engram-lookahead) |
| `STRIX_DS41_ENGRAM_SPLIT_READ` | deepseek | on | [ds-engram-split-read](optimizations.md#ds-engram-split-read) |
| `STRIX_DS41_EXPERT_SLOTS` | deepseek | ON | [ds-core](optimizations.md#ds-core) |
| `STRIX_DS41_IDX_CAND_FILTER` | deepseek | auto | [ds-index](optimizations.md#ds-index) |
| `STRIX_DS41_IDX_DIRECT` | deepseek | auto | [ds-index](optimizations.md#ds-index) |
| `STRIX_DS41_LATE_HC_LAYERS` | deepseek | auto | [ds-overlap](optimizations.md#ds-overlap) |
| `STRIX_DS41_MOE_READY` | deepseek | auto | [ds-ready](optimizations.md#ds-ready) |
| `STRIX_DS41_NORM_ILP` | deepseek | on | [ds-exact-decode-launches](optimizations.md#ds-exact-decode-launches) |
| `STRIX_DS41_OVERLAY` | deepseek | auto | [ds-packs](optimizations.md#ds-packs) |
| `STRIX_DS41_PREFETCH_ROW_MB` | deepseek | auto | [ds-prefetch](optimizations.md#ds-prefetch) |
| `STRIX_DS41_PREFETCH_SIDE` | deepseek | auto | [ds-prefetch](optimizations.md#ds-prefetch) |
| `STRIX_DS41_PREPARED_LOAD` | deepseek | ON: discover matching local pack | [ds-prepared-load](optimizations.md#ds-prepared-load) |
| `STRIX_DS41_PREPARED_ROOT` | deepseek | ON: discover matching local pack | [ds-prepared-load](optimizations.md#ds-prepared-load) |
| `STRIX_DS41_READY_LEAN` | deepseek | auto | [ds-ready](optimizations.md#ds-ready) |
| `STRIX_DS41_READY_READS_ONLY` | deepseek | auto | [ds-ready](optimizations.md#ds-ready) |
| `STRIX_DS41_RTX_BASELINE` | deepseek-rtx | fast path | [rtx-kernels](optimizations.md#rtx-kernels) |
| `STRIX_DS41_SERVE_SCHED` | deepseek | auto | [ds-scheduling](optimizations.md#ds-scheduling) |
| `STRIX_DS41_SERVE_SERVICE_MS` | deepseek | 250 ms soft target; short-first on | [deepseek-v41-pair-scheduler](engine/serving/serving.md#deepseek-v41-pair-scheduler) |
| `STRIX_DS41_SERVE_SHORT_FIRST` | deepseek | 250 ms soft target; short-first on | [deepseek-v41-pair-scheduler](engine/serving/serving.md#deepseek-v41-pair-scheduler) |
| `STRIX_DS41_SERVE_WARM` | deepseek | auto | [ds-warm](optimizations.md#ds-warm) |
| `STRIX_DS41_SHARED_DOWN_FUSED` | deepseek | auto | [ds-shared-down](optimizations.md#ds-shared-down) |
| `STRIX_DS41_SHARED_GROUPED` | deepseek | ON | [ds-shared-grouped](optimizations.md#ds-shared-grouped) |
| `STRIX_DS41_TOUCH_BATCH` | deepseek | on | [ds-exact-decode-launches](optimizations.md#ds-exact-decode-launches) |
| `STRIX_DS41_TRELLIS` | deepseek | auto | [ds-packs-trellis](optimizations.md#ds-packs-trellis) |
| `STRIX_DS41_TRELLIS_DENSE_FULL` | deepseek | auto | [ds-packs-trellis](optimizations.md#ds-packs-trellis) |
| `STRIX_DS41_TRELLIS_HEADOUT` | deepseek | auto | [ds-packs-trellis](optimizations.md#ds-packs-trellis) |
| `STRIX_DS41_TRELLIS_MIX` | deepseek | auto | [ds-packs-trellis](optimizations.md#ds-packs-trellis) |
| `STRIX_DS41_TRELLIS_OA_GROUP` | deepseek | auto | [ds-trellis](optimizations.md#ds-trellis) |
| `STRIX_DS41_TRELLIS_OB_READY` | deepseek | auto | [ds-ready](optimizations.md#ds-ready) |
| `STRIX_DS41_TRELLIS_ROW_VIEWS` | deepseek | on | [ds-exact-decode-launches](optimizations.md#ds-exact-decode-launches) |
| `STRIX_DS41_TRELLIS_SITES` | deepseek | auto | [ds-packs-trellis](optimizations.md#ds-packs-trellis) |
| `STRIX_EAGER_CODE_LOAD` | qwen | ON | [eager-code-object-loading](optimizations.md#eager-code-object-loading) |
| `STRIX_F422_COST_OVERLAP` | nemochonk (HIP) | on (`1`, exact flag) | Cost-aware TP/EP overlap partitioning for routed MoE experts across `attn_ar` and `sh_ar` on the host-binned path (`STRIX_F422_GPU_GROUPED_MOE=0`; shared `include/strix/moe/overlap_partition.hpp`, rollback `=0`; `src/models/nemochonk/flash_fast.cuh`). |
| `STRIX_F422_DECODE_AR_OVERLAP` | nemochonk (HIP) | on (`1`, exact flag) | Overlaps decode all-reduce for `world=2` only. Set `=0` to roll back. |
| `STRIX_F422_GPU_GROUPED_MOE` | nemochonk (HIP) | off (`0`, exact flag) | Opt-in GPU-resident grouped MoE dispatch via `src/moe_core/grouped_mxfp4_dispatch.hpp` (replaces per-layer host binning and serial per-expert kernel launches with GPU CSR planning, `ItemQueue` grouped W1/W2 WMMA launches, and deterministic ascending-expert-ID combine with zero unordered atomics; rollback `=0`; `src/models/nemochonk/flash_fast.cuh`). |
| `STRIX_F422_Q8_HEAD_BATCH` | nemochonk (HIP) | on (`1`, exact flag) | Batches Q8 head work. The EP2 handshake checks that both ranks agree. Set `=0` to roll back. |
| `STRIX_F422_REPLICATE_SHARED` | nemochonk (HIP TP2+EP2) | off (`0`, exact flag) | Opt-in full shared-expert replication on both TP2+EP2 ranks via `include/strix/moe/shared_expert_partition.hpp` (`+736.3 MiB`/rank IU4 for 36 trunk MoE layers, `+756.8 MiB` with MTP); cuts decode wire `-35.36%` (`1,146,880 → 741,376 B/tok/dir`), overlaps replicated shared GEMV on `stream_sh_` with EP2 exchange, and eliminates 36 shared all-reduces in prefill; verified across ranks at pair open (`src/models/nemochonk/flash_fast.cuh`, `src/models/nemochonk/run.cu`). |
| `STRIX_F422_SMALLM_TILES` | nemochonk (HIP) | on (`1`, exact flag) | Small-M Wave32 `W4A16` tile specialization (`16/32/48/64/80/96`-row CTA wave counts + narrow-N `TC=4/8` column tiles and full LDS W2 scale caching for `TC<=8` via shared `src/core/f16_dense_tall_plan.hpp`, rollback `=0`; `src/models/nemochonk/flash_w4a16.cuh`). |
| `STRIX_F422_TS_T1_OVERLAP` | nemochonk (CUDA) | on (`1`, strict flag) | TierStream T1 overlap when built with `STRIX_ROW_TIERSTREAM`; `0` disables overlap (`src/models/nemochonk/flash_fast_cuda.cuh`). |
| `STRIX_FORWARD_GRAPH_UMA_ZERO_COPY` | shared serve (HIP UMA) | on (`1`, exact flag) | Enables UMA zero-copy graph input staging on integrated HIP devices (discrete GPUs and CUDA always keep separate pinned host + device staging); `0` disables (`include/strix/serve/forward_graphs.hpp`). |
| `STRIX_HY4_FUSED_HC` | hy4 (HIP) | on (`1`, strict flag) | Fused HC mix + collapse + RMSNorm via `src/core/hc_collapse_rms.hpp` (−168 launches/pass, `−0.30..−0.50 ms` @ 6L `gfx1151`, bit-identical); `0` restores unfused (`src/hy4/hip/hy4_hip_forward.hip`). |
| `STRIX_HY4_SCREENED_LM_HEAD` | hy4 (HIP, CUDA) | on (`1`, flag) | Auto-enabled EXACT Cauchy-Schwarz screened greedy LM head on single-node decode when VRAM headroom allows (`0` disables; reset on TP2; `src/hy4/hip/hy4_hip_forward.hip`, `src/cuda/models/hy4/hy4_cuda_forward.cu`). |
| `STRIX_HY4_SEAM_BF16` | hy4 (HIP layer pair) | on (`1`) | Exact BF16 layer-pipeline seam (`49,152 → 24,576 B/row`, fail-closed); `0` restores FP32 (`src/hy4/hip/hy4_hip_forward.hip`, `src/hy4/hip/hy4_hip_plan.hpp`). |
| `STRIX_HY4_TP_DEVICE_EXCHANGE` | hy4 (HIP TP2 serve) | off (`0`) | Opt-in `DeviceExchange` A/B with `--transport usb4gpu`; reports real `gather_route` (`src/hy4/serve/session_service.cpp`, `src/hy4/serve/hip_session.cpp`). |
| `STRIX_HY4_TP_PREFILL_ROUTE` | hy4 (HIP TP2 serve) | `auto` (`auto` / `one` / `stages` / `ring`) | TP2 served prompt prefill route (same values as `--prefill-route`; `src/hy4/serve/session_service.cpp`). |
| `STRIX_HY4_TP_VERIFY_SPLIT_HEAD` | hy4 (HIP TP2) | on (`1`) | Split TP2 greedy verify LM head with exact 8 B/row finite argmax join (`−3.1 ms` constant @ `R=1..8` TP2 loopback, `vocab=120,832`); both ranks must agree (`src/hy4/hip/hy4_hip_rows.hpp`). |
| `STRIX_PAIR_SEAM_BF16` | shared pair (`pair::layers`) | off (`0`) | Shared exact BF16 layer-pipeline seam lever declaration (`include/strix/pair/layer_pipeline.hpp`). |
| `STRIX_TIERSTREAM_*` | shared TierStream | TOML `[tierstream.policy]` | Runtime `TierPolicy` env overrides (`EVICT`, `SEED`, `LANDINGS_PER_LOOKAHEAD`, `LANDING_TTL`, `DISK_QUEUE`, `CLEAN_COPIES`, `BANK_KEEP`, `WB_DEFER`, `WB_STREAM`, `WINPF_ENABLE`, `WINPF_PRIOR`, `WINPF_PRIOR_LAYERS`, `WINPF_PRIOR_PMIN`); precedence `default < TOML < env < CLI` ([tierstream-residency.md](engine/memory/tierstream-residency.md#runtime-policy-tierstreampolicy)). |
| `STRIX_QWEN_CLI_SCREENED_LM_HEAD` | qwen (HIP CLI) | off | Set to 1 to try screened Q8_0 greedy selection for eager FAST/TURBO AR, including serial continuation after known prompts. Requires BF16 hidden rows and Q8 prefetch. Sampling and full-logit observers retain full output. Check `cli_screened_lm_head` for admission. Pending device and quality gates. |
| `STRIX_QWEN_CLI_SCREENED_Q6K_HEAD` | qwen (HIP CLI) | 0 | Experimental type 14 head for FAST/TURBO plain greedy with BF16 activations. Requires `STRIX_QWEN_CLI_SCREENED_LM_HEAD=1` and `STRIX_QWEN_CLI_SCREENED_LM_HEAD_BITS=6`. Pass 2 reads original Q6_K rows with the generic 256-thread tree, including all rows on overflow. Device parity and performance pending. |
| `STRIX_QWEN_CLI_SCREENED_LM_HEAD_BITS` | qwen (HIP CLI) | 4 | Select `4` or experimental `6` for the screened CLI Q8_0 plane. Q6_K requires `6`. Other values are rejected when constructing the CLI screen. Serving and prefix windows keep their own settings. |
| `STRIX_QWEN_CLI_SCREENED_LM_HEAD_STATS` | qwen (HIP CLI) | off | Set to 1 with the admitted screened CLI head for one stderr summary at teardown. Steps count completed selections. Fallbacks include capacity overflows and safety guards. Candidate min/avg/max include overflow counts and exclude guards (zeros if samples=0). Adds a state copy per step. Disable for timing. |
| `STRIX_QWEN_PREFIX_SCREENED_LM_HEAD` | qwen (HIP windows) | off | Set to 1 for eligible FAST/TURBO greedy Q8 prefetch windows, including MTP verification. Independent of CLI AR. Pending device and quality gates. |
| `STRIX_QWEN_SCREENED_LM_HEAD` | qwen (HIP serving) | on | Controls the FAST/TURBO serving screen. `STRIX_SCREENED_HEAD=0` disables non-tiered screening across all three routes. |
| `STRIX_QRTX_SCREENED_HEAD`, `STRIX_QRTX_SCREENED_HEAD_BITS` | qwen (CUDA) | `0` (off), `8` (`2` / `4` / `8`) | Opt-in CUDA Qwen screened LM head and screening bit width (`src/cuda/models/qwen/qwen_prefill_driver.cu`); 8-bit fixes the 2/4-bit `-10%` regression but is ~wash vs `=0` (`+548.5 MiB` VRAM). |
| `STRIX_SERVE_BURST_PREFIX` | shared serve cohort | on (`1`, strict flag) | Auto-enables `burst_prefix_rows` on lane-state-capable cohort backends (`src/serve/cohort_decode.cpp`); `0` disables. |
| `STRIX_SERVE_DISK_ROOT_CACHE` | shared serve cohort | off (`0`, strict flag) | Opt-in disk persistence for `stable_prefix` root checkpoints (`src/serve/cohort_lane_store.cpp`). |
| `STRIX_SERVE_DISK_ROOT_MAX_MB` | shared serve cohort | `4096` (MiB, `>= 1`) | Byte quota for `STRIX_SERVE_DISK_ROOT_CACHE` directory; oldest `root-*` entries are evicted under nonblocking exclusive lock (`src/serve/cohort_lane_store.cpp`). |
| `STRIX_CUDA_QWEN_CACHE_ROOT` | qwen (CUDA) | off (`0`, strict flag) | Opt-in root prefix checkpoint caching in CUDA Qwen serving (`include/strix/cuda/qwen_prefix_plan.hpp`). |
| `STRIX_MUSE_CAUSAL_REUSE` | muse_glimmer | off (`0`, exact flag) | Experimental HIP contiguous target split attention. Pair adjacent query heads within even KV groups. Requires active fractional WMMA and agreement on both TP ranks. Set to 0 for single-head loads. |
| `STRIX_MUSE_CAUSAL_ADAPTIVE` | muse_glimmer | off (`0`, exact flag) | Same HIP route and rank requirements. Use 4/8/16/32 active splits for visible lengths up to 512/2048/8192/above, independently per row. Changes FP32 reduction order. Set to 0 for fixed 32. |
| `STRIX_MUSE_KV4_PACK` | muse_glimmer | off (`0`, strict flag) | Opt-in 4-bit KV cache packing when `nvfp4` is not active (`src/models/muse_glimmer/reference.cu`). |
| `STRIX_MUSE_MLP_IU4A4` | muse_glimmer | off (`0`, exact flag) | Opt-in native `gfx1151` IU4/W4A4 fused dense MLP gate/up prefill via `FractionalG256Segments` (requires `STRIX_FRACTIONAL_WMMA=1`, TP2-negotiated, rollback `=0`; `src/models/muse_glimmer/reference.cu`). |
| `STRIX_MUSE_MLP_DOWN_IU4A4` | muse_glimmer | off (`0`, exact flag) | Opt-in native `gfx1151` IU4/W4A4 dense MLP `down_proj` prefill with fused SwiGLU quantisation and TP2 column-overlap support (requires `STRIX_FRACTIONAL_WMMA=1`, TP2-negotiated via handshake bit `64U`, rollback `=0` to `fractional_wmma`; `src/models/muse_glimmer/reference.cu`). |
| `STRIX_MUSE_PREFILL_ALIGNED_BODY` | muse_glimmer | off (`0`, exact flag) | Opt-in 128-row aligned body/tail prompt pass splitting for Muse-Glimmer HIP prefill (`src/models/muse_glimmer/reference.cu`). |
| `STRIX_TP2_DECODE_COMPACT_WIRE` | shared pair (`int8_g256_wire`), muse_glimmer, nemochonk (HIP fast) | `fp32` on muse_glimmer, `bf16` on nemochonk (`fp32` / `bf16` / `int8`) | Opt-in compact TP2/EP2 decode wire (`bf16` packed or `int8`/`int8_g256` group-256), symmetrically negotiated in startup handshake (`min(mine, peer)`) so ranks never mismatch; rollback `fp32` on muse_glimmer or `bf16`/`fp32` on nemochonk (`include/strix/pair/int8_g256_wire.hpp`, `src/models/muse_glimmer/reference.cu`, `src/models/nemochonk/flash_fast.cuh`, `src/models/nemochonk/run.cu`). |
| `STRIX_TP2_LOCAL_PEAKS` | shared TP2 (`MappedReduction`, muse_glimmer) | off (`0`, exact flag) | Opt-in per-shard (local-peak) dynamic A8 quantization on TP2 row-parallel projections (`o_proj`, `down_proj`); eliminates the `104` tiny (`<= 64 B`) USB4 row-peak round-trips per target step (`221 -> 117` per fused `DF_B=16` cycle; TP2-negotiated, rollback `=0`; `include/strix/dist/mapped_reduction_hip.hpp`, `src/models/muse_glimmer/reference.cu`). |
| `STRIX_SERIAL_GRAPH_UMA_ZERO_COPY` | qwen (HIP UMA) | on (`1`, exact flag) | Uses mapped coherent UMA zero-copy auxiliary allocation for whole-graph execution on integrated `gfx1151` devices; `0` forces separate device `hipMalloc` (`src/hip_serial_graph.hip`). |
| `STRIX_EMBED_BUILD_INFO` | qwen | ON | [configured-build-evidence](operations/startup-preflight.md#configured-build-evidence) |
| `STRIX_GLM_ATTN` | glm | fast | [glm-attn-fast](optimizations.md#glm-attn-fast) |
| `STRIX_GLM_BASELINE` | glm | fast path | [glm-identity](optimizations.md#glm-identity) |
| `STRIX_GLM_BOUNDARY` | glm | 1 | [glm-xfer-boundary-fused](optimizations.md#glm-xfer-boundary-fused) |
| `STRIX_GLM_HC_NORM` | glm | 1 (set by the rank app) | [glm-hc-norm-fused](optimizations.md#glm-hc-norm-fused) |
| `STRIX_GLM_HC_PRE_V` | glm | 7 | [glm-hc-pre-v7](optimizations.md#glm-hc-pre-v7) |
| `STRIX_GLM_HC_SITE` | glm | 1 (engine default) | [glm-hc-site](optimizations.md#glm-hc-site) |
| `STRIX_GLM_KDA_LANES` | glm | on (2ct at one row, cqst at 2..8 rows) | [glm-kda-tree](optimizations.md#glm-kda-tree) |
| `STRIX_GLM_KDA_TREE` | glm | on (2ct at one row, cqst at 2..8 rows) | [glm-kda-tree](optimizations.md#glm-kda-tree) |
| `STRIX_GLM_MAX_ROWS_AUTO` | glm | 8192 for two-rank decode prompt prefi... | [glm-max-rows-auto](optimizations.md#glm-max-rows-auto) |
| `STRIX_GLM_MOE` | glm | fast | [glm-moe-fast](optimizations.md#glm-moe-fast) |
| `STRIX_GLM_POST` | glm | fast | [glm-post-exchange-fast](optimizations.md#glm-post-exchange-fast) |
| `STRIX_GLM_SERVE_G2` | glm | on (with MTP) | [glm-serve-g2](optimizations.md#glm-serve-g2) |
| `STRIX_GLM_SERVE_SAMPLED_MTP` | glm | off | [glm-serve-sampled-mtp](optimizations.md#glm-serve-sampled-mtp) |
| `STRIX_GLM_SERVE_PREFILL_UNITS` | glm | 1 | a long prompt admitted under load is cut into layer units, not token chunks; `0` = token chunks; [GLM page](models/glm-5.3/README.md) |
| `STRIX_GLM_STEP_FLAG` | glm | 1 (engine default) | [glm-step-flag](optimizations.md#glm-step-flag) |
| `STRIX_GLM_PF_MTP_TRIM` | glm | 1 (engine default) | [glm-pf-mtp-trim](optimizations.md#glm-pf-mtp-trim) |
| `STRIX_GLM_PF_WIRE_BF16` | glm | on under FAST and TURBO on the two-rank pair | [glm-pf-wire-bf16](optimizations.md#glm-pf-wire-bf16) |
| `STRIX_GLM_TIERB` | glm | fused | [glm-attn-tierb-fused](optimizations.md#glm-attn-tierb-fused) |
| `STRIX_IU4_ONE_SWEEP` | qwen (27B HIP) | 1 | [qwen27-hip-decode-step](optimizations.md#qwen27-hip-decode-step) |
| `STRIX_LOOP_LORA_GROUP` | qwen (27B HIP) | 1 | [qwen27-hip-loop-lora-group](optimizations.md#qwen27-hip-loop-lora-group) |
| `STRIX_LM_HEAD_COHORT_LEAN` | qwen | 1 | [qwen-lm-head-cohort-lean](optimizations.md#qwen-lm-head-cohort-lean) |
| `STRIX_LM_HEAD_ROWS_LEAN` | qwen | 2 | [qwen-lm-head-rows-lean](optimizations.md#qwen-lm-head-rows-lean) |
| `STRIX_MINIMAX_GU4_SCALAR` | minimax | ON (build time) | [mm-gu4](optimizations.md#mm-gu4) |
| `STRIX_MMX_CRC` | minimax | deferred | [mm-xfer-crc-deferred](optimizations.md#mm-xfer-crc-deferred) |
| `STRIX_MMX_MOE_DOWN_SPLIT` | minimax | 1 | [mm-moe-down-split](optimizations.md#mm-moe-down-split) |
| `STRIX_MMX_MOE_GU_INTERLEAVE` | minimax | 1 | [mm-moe-gu-interleave](optimizations.md#mm-moe-gu-interleave) |
| `STRIX_MMX_MOE_PIPE` | minimax | 2 | [mm-moe-pipe](optimizations.md#mm-moe-pipe) |
| `STRIX_MMX_MOE_SINGLE` | minimax | 1 | [mm-moe-single](optimizations.md#mm-moe-single) |
| `STRIX_MMX_MOE_TIGHT_GRID` | minimax | 1 | [mm-moe-tight-grid](optimizations.md#mm-moe-tight-grid) |
| `STRIX_MMX_MOE_WIDE` | minimax | 2 | [mm-moe-wide](optimizations.md#mm-moe-wide) |
| `STRIX_MM_ATTEND_DIET` | minimax | 1 | [mm-attend-diet](optimizations.md#mm-attend-diet) |
| `STRIX_MM_BASELINE` | minimax | fast path | [mm-moe-wide](optimizations.md#mm-moe-wide) |
| `STRIX_MM_INDEX_CONC` | minimax | 1 | [mm-index-conc](optimizations.md#mm-index-conc) |
| `STRIX_MM_LOOKUP` | minimax | 1 | [mm-serve-lookup](optimizations.md#mm-serve-lookup) |
| `STRIX_MM_MARKOV` | minimax | cand, C 4096, H 8192, top-C v2 | [mm-markov-cand](optimizations.md#mm-markov-cand) |
| `STRIX_MM_MARKOV_C` | minimax | cand, C 4096, H 8192, top-C v2 | [mm-markov-cand](optimizations.md#mm-markov-cand) |
| `STRIX_MM_MARKOV_H` | minimax | cand, C 4096, H 8192, top-C v2 | [mm-markov-cand](optimizations.md#mm-markov-cand) |
| `STRIX_MM_MARKOV_TOPC` | minimax | cand, C 4096, H 8192, top-C v2 | [mm-markov-cand](optimizations.md#mm-markov-cand) |
| `STRIX_MM_SELECT_ONCE` | minimax | 1 | [mm-select-once](optimizations.md#mm-select-once) |
| `STRIX_MM_SERVE_GAP_MS` | minimax | interleave for pre-existing decoders;... | [minimax-serve-strix-minimax-serve](engine/serving/serving.md#minimax-serve-strix-minimax-serve) |
| `STRIX_MM_SERVE_NEST` | minimax | ON; GPU measured | [minimax-serve-strix-minimax-serve](engine/serving/serving.md#minimax-serve-strix-minimax-serve) |
| `STRIX_MM_SERVE_SCHED` | minimax | interleave for pre-existing decoders;... | [minimax-serve-strix-minimax-serve](engine/serving/serving.md#minimax-serve-strix-minimax-serve) |
| `STRIX_MM_SERVE_SERVICE_MS` | minimax | interleave for pre-existing decoders;... | [minimax-serve-strix-minimax-serve](engine/serving/serving.md#minimax-serve-strix-minimax-serve) |
| `STRIX_MM_SERVE_SHORT_FIRST` | minimax | interleave for pre-existing decoders;... | [minimax-serve-strix-minimax-serve](engine/serving/serving.md#minimax-serve-strix-minimax-serve) |
| `STRIX_MM_SERVE_TIMELINE` | minimax | interleave for pre-existing decoders;... | [minimax-serve-strix-minimax-serve](engine/serving/serving.md#minimax-serve-strix-minimax-serve) |
| `STRIX_MM_XB_INPLACE` | minimax | 1 | [mm-xb-inplace](optimizations.md#mm-xb-inplace) |
| `STRIX_MM_XB_POSTILP` | minimax | 2 | [mm-xb-postilp](optimizations.md#mm-xb-postilp) |
| `STRIX_MM_XB_PUBLISH` | minimax | 1 | [mm-xb-publish](optimizations.md#mm-xb-publish) |
| `STRIX_MM_XB_WAIT` | minimax | 1 | [mm-xb-wait](optimizations.md#mm-xb-wait) |
| `STRIX_MM_XB_WARM` | minimax | 8 | [mm-xb-warm](optimizations.md#mm-xb-warm) |
| `STRIX_MM_XB_WARM_O` | minimax | 8 | [mm-xb-warm-o](optimizations.md#mm-xb-warm-o) |
| `STRIX_MODEL_PREFAULT` | qwen | ON | [registration-prefault](optimizations.md#registration-prefault) |
| `STRIX_MODEL_COPY_REGISTERED` | qwen | AUTO | [resident-copy-registered-source](optimizations.md#resident-copy-registered-source) |
| `STRIX_MODEL_REGISTER_MLOCK` | qwen | ON when RLIMIT_MEMLOCK covers the reg... | [registered-page-lock](optimizations.md#registered-page-lock) |
| `STRIX_PLE_PREISSUE` | qwen | ON | [qwen-ple-preissue](optimizations.md#qwen-ple-preissue) |
| `STRIX_PLE_RECLAIMABLE` | qwen | auto | [qwen-l1](optimizations.md#qwen-l1) |
| `STRIX_PLE_REWARM` | qwen | ON (bounded) | [serving-ple-table-re-warm](optimizations.md#serving-ple-table-re-warm) |
| `STRIX_PLE_ROLLING` | qwen | table-backed QSA MTP pool and rolling... | [qwen-yarn-mtp](optimizations.md#qwen-yarn-mtp) |
| `STRIX_PLE_PREPARED_ROWS_SERVE` | qwen | ON | [prompt-group-ple-gather-staging](optimizations.md#prompt-group-ple-gather-staging) |
| `STRIX_PLE_WARM_PARALLEL` | qwen | ON | [qwen-ple-warm-parallel](optimizations.md#qwen-ple-warm-parallel) |
| `STRIX_PLE_WINDOW_WARM` | qwen | ON | [qwen-ple-warm](optimizations.md#qwen-ple-warm) |
| `STRIX_PREFLIGHT` | qwen | ON | [operations/startup-preflight.md](operations/startup-preflight.md) |
| `STRIX_PROMPT_BATCH_AUTO` | qwen | ON | [prompt-group-size-by-load](optimizations.md#prompt-group-size-by-load) |
| `STRIX_PROMPT_BATCH_AUTO_QUEUE` | qwen | ON | [prompt-group-size-by-load](optimizations.md#prompt-group-size-by-load) |
| `STRIX_QSA_ATTEND_BATCH` | qwen | 1 | [qwen-qsa-attend-batch](optimizations.md#qwen-qsa-attend-batch) |
| `STRIX_QSA_INDEX_ROWS` | qwen | 1 | [qwen-qsa-index-rows](optimizations.md#qwen-qsa-index-rows) |
| `STRIX_QSA_NORM_GROUP` | qwen | 1 | [qwen-qsa-norm-group](optimizations.md#qwen-qsa-norm-group) |
| `STRIX_QSA_SCORE_PARK` | qwen | 1 | [qwen-qsa-score-park](optimizations.md#qwen-qsa-score-park) |
| `STRIX_QSA_SCORE_ROWS64` | qwen | 1 (from 65,536 blocks; per-group 64-r... | [qwen-qsa-score-rows64](optimizations.md#qwen-qsa-score-rows64) |
| `STRIX_QSA_UNION_MERGE` | qwen | 1 (from 49,152 blocks; range form below) | [qwen-qsa-union-merge](optimizations.md#qwen-qsa-union-merge) |
| `STRIX_QSA_WINDOW_ATTN_V2` | qwen | 1 | [qwen-qsa-window-grouped-score](optimizations.md#qwen-qsa-window-grouped-score) |
| `STRIX_QWEN_ALLON` | qwen | OFF (opt-in: STRIX_QWEN_ALLON=1 / exa... | [qwen-all-on-composition-profile](optimizations.md#qwen-all-on-composition-profile) |
| `STRIX_QWEN_LEVER_EXT` | qwen | ON (unset = all; STRIX_QWEN_LEVER_EXT=0 restores the incumbent kernels) | [qwen-lever-ext](optimizations.md#qwen-lever-ext) |
| `STRIX_QWEN_TAIL_LARGE` | Qwen CUDA tests only | `tests/cuda/qwen_prefill_e2e.cu` | [qwen-rtx-tail-large](optimizations.md#qwen-rtx-tail-large) |
| `STRIX_RELEASE_EVENTS` | qwen | ON | [operations/startup-preflight.md](operations/startup-preflight.md) |
| `STRIX_ROUTER_STAGE_ACT` | qwen | ON | [qwen-router](optimizations.md#qwen-router) |
| `STRIX_SERVE_HEALTH_RECORD` | qwen | ON | [operations/service-health.md](operations/service-health.md) |
| `STRIX_SERVE_OBSERVE_EXPIRY_S` | deepseek | 60 seconds | [ds-observation](optimizations.md#ds-observation) |
| `STRIX_QRTX_EXPERT_WIDE_TILE` | qwen-rtx | off (`1` = on with the builtin threshold, `N` = on from N rows per expert) | [qwen-rtx-expert-wide-tile](optimizations.md#qwen-rtx-expert-wide-tile) |

### Debug only (7)

| Toggle | Engine | Default | Details |
|---|---|---|---|
| `STRIX_POWER_SAMPLER` | platform | ON | [platform-power-receipt](optimizations.md#platform-power-receipt) |
| `STRIX_ROUTE_RECEIPT` | platform | ON | [platform-route-receipt](optimizations.md#platform-route-receipt) |
| `STRIX_DS41_OB_READY_EPILOGUE` | deepseek | auto | [ds-ready](optimizations.md#ds-ready) |
| `STRIX_SERVE_BACKEND_PROBE` | qwen | ON | [operations/service-health.md](operations/service-health.md) |
| `STRIX_MOE_ROUTES_OUT` | qwen-rtx (shared MoE route tap) | off | FAST gate: record every router call's expert ids and weights to FILE; [route tap](../include/strix/moe/route_file.hpp) |
| `STRIX_MOE_ROUTES_IN` | qwen-rtx (shared MoE route tap) | off | FAST gate: replay recorded ids and weights call by call (layer, rows, top-k must match); [route tap](../include/strix/moe/route_file.hpp) |
| `STRIX_MOE_ROUTE_NULL` | qwen-rtx (shared MoE route tap) | off | FAST gate null control `LAYER[:SEED]`: layer's selected weights move by one FP32 ulp; [route tap](../include/strix/moe/route_file.hpp) |
| `STRIX_MOE_ROUTE_HIST` | shared MoE route tap | off | Calibration: per (layer, expert) routed rows, sum and sum of squares of the selected weights, written to FILE as `strix-route-hist/v1` JSON when the segment closes; never changes a route; [route tap](../include/strix/moe/route_file.hpp) |
| `STRIX_HIP_W2_PAIR_DEDUP` | Nano (HIP) | off | Experimental routed pair-sparse W2. Pair equal expert IDs for 2–160 slots, sharing live packed words. Requires existing pair admission. Set 0 for independent slots. Device parity and speed pending. |
| `STRIX_F422_DEVICE_ROUTE_TAG` | nemochonk-flash (HIP) | off | Compute FNV-1a route tag on device and publish checksum only to coherent staging |
| `STRIX_NANO_DEVICE_WINNERS` | nemochonk-nano (HIP EP2) | off | Exchange packed `(score, id, error)` winners on device in split-vocab multislot decode |
| `STRIX_MM_STEP_EVENT` | minimax (HIP) | off | Use stream completion event instead of device-wide fence on run-ahead xfer |
| `STRIX_GLM_CHAIN_WINNER` | glm5 (HIP) | off | Chain single-row greedy winner into next embedding token buffer |
| `STRIX_HY4_TRACE_MTP_READS` | hy4 (HIP) | off | Diagnostic counter for completed synchronous MTP feed reads |
| `STRIX_FLASH_W2_PAIR_VERIFY34` | nemochonk-flash (HIP) | off | Experimental 3–4 row W2 pair verification; requires `STRIX_FLASH_W2_PAIR_SPARSE=1` (non-exact vs grouped kernel) |
| `STRIX_GLM_MOE_TRIM_ROWS` | glm5 (HIP) | off | Trim non-pipe SG2 trellis launches to 5/6/7 rows; requires `STRIX_GLM_MOE_SG=2` or `STRIX_MOE_EXL3_SPLITK1=0` (default auto picks SG32) |
