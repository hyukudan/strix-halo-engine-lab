# DeepSeek V4.1 Flash: the USB4 pair, the RTX pipeline split and the standalone RTX

[English](README.md) · [Español](README.es.md) · [Main README](../../../README.md)

DeepSeek V4.1 Flash (1017 checkpoint) runs in three Production configurations: two Strix Halo nodes over USB4
(expert tensor parallel decode, expert parallel device prefill, DSpark speculative decode, batched decode, HTTP server),
the same pair with an RTX PRO 6000 running layers 0-21 over 1 GbE, and the whole model on one RTX PRO 6000 under
Windows. This page keeps every published measurement with its build and conditions, the launch commands and the
profiles. How the tables are read and what "exact" covers: [methodology](../../methodology.md). Build instructions:
[getting started](../../getting-started/README.md), [two nodes over USB4](../../pair.md)
and [two-node memory admission](../../engine/serve/two-node.md#deepseek-v41-flash).

## Implementation and research

- **Model contract** · [Checkpoint](model-contract.md), [layer](layer.md), [attention](attention.md), [MoE](moe.md), [formats](formats.md) and [prefill](prefill.md).
- **Placement and serving** · [Expert server](expert-server.md), [expert TP2 identity](expert-tp2-i1152-v1.md), [16-row batching](batch-rows16.md) and [state transfer](state-transfer-v2.md).
- **Weight decoding** · [Trellis K5](trellis-k5-v1.md) and [Trellis library interface](trellis-library-api.md).
- **CUDA implementation** · [Numerical identity](cuda-numeric-identity.md), [attention](cuda-attention.md), [fast attention](cuda-fast-attention.md), [decode fusions](cuda-decode-fusions.md) and [bounded-pass prefill](cuda-bounded-pass-prefill.md).
- **Research** · [CUDA prefill MoE pilot](cuda-prefill-moe-pilot.md).

<a id="deepseek-pair"></a>

## Run: the pair

**Weights:**
- **1214 checkpoint (`rot-lut` S2, `3.0242 bpw` + native Engram + `DSpark-MXFP4`, recommended for 2× Strix Halo):** [hyukudan/DeepSeek-V4.1-Flash-1214-strix-rotlut-S2](https://huggingface.co/hyukudan/DeepSeek-V4.1-Flash-1214-strix-rotlut-S2)
- **1214 single-GPU / single-node tier (calibrated EXL3 Trellis `K2+K1`, `1.1694 bpw`, `74.00 GiB`, fits 1× Strix Halo 128 GB or 1× RTX PRO 6000 96 GB with `DSpark-MXFP4`):** [hyukudan/DeepSeek-V4.1-Flash-1214-strix-k2k1-74g](https://huggingface.co/hyukudan/DeepSeek-V4.1-Flash-1214-strix-k2k1-74g) — `1,026.5 tok/s` prefill / `46.8` C1 / `60.8` C4 on 1× Strix Halo; `97.4`–`124.4` plain / `160.6`–`186.1` DSpark / `1,510`–`1,605` prefill on 1× RTX PRO 6000.
- **1017 checkpoint (legacy EXL3/GGUF):** [hyukudan/deepseek-v4.1-flash-gguf-mirror](https://huggingface.co/hyukudan/deepseek-v4.1-flash-gguf-mirror) (the GGUF),
[hyukudan/DeepSeek-V4.1-Flash-1017-strix-dense-U6](https://huggingface.co/hyukudan/DeepSeek-V4.1-Flash-1017-strix-dense-U6) (dense overlay) and
[hyukudan/DeepSeek-V4.1-Flash-1017-strix-trellis-EXL3](https://huggingface.co/hyukudan/DeepSeek-V4.1-Flash-1017-strix-trellis-EXL3)
(trellis packs; production is `ours-K4` plus the `ours-K5` head, as listed in `mixB.txt`). Directory layout:
[reproduce](../../reproduce.md).

**Hardware:** two Strix Halo nodes with 128 GB each, linked by two USB4 cables (one also works), with the
[strix-halo-usb4-driver](https://github.com/hyukudan/strix-halo-usb4-driver) module built for the running kernel.

From a fresh checkout, [`scripts/pair/ds41-pair`](../../pair-setup.md) sets up both nodes (preflight, USB4 driver,
build, verified weights, launch, exact smoke test). By hand: run one rank on each node with matching assets and
environment; set `R` to 0 or 1 locally:

```sh
./build/strix-deepseek41-serve MODEL.gguf --rank R --transport usb4auto
```

The resolver discovers production packs and the drafter, enables TP attention and device prefill,
and discovers matching offline-prepared expert packs. A missing prepared pack uses the original loader
with a notice; execution never prepares packs itself. Bounded agent prefix retention is on by default.
See [production defaults](production-defaults.md),
[one-time expert preparation](prepared-load.md),
[prefix caching](../../engine/serving/prefix-state-cache.md#deepseek-pair-agent-prefix-cache),
[long contexts](long-context.md) and
[hot-expert placement](hot-placement.md).

Every pair app (`rank`, `batch`, `prefill`, `serve`) accepts `--profile exact|fast|turbo`.
Use the same tier on both ranks. FAST and TURBO keep the previous prefill arithmetic
outside the D1 receipt. Explicit environment switches remain available for experiments.
`--print-effective-config` shows the startup resolution.
See [the pair profile and receipt scope](production-defaults.md#product-profiles).

**RTX + pair:** use the [pipeline stage launch contract](pipeline-stages.md).
The RTX runs layers 0–21; the pair runs layers 22–39 and the head. Preserve the declared composed
identity and its assets when comparing references.

<a id="deepseek-standalone-rtx"></a>

## Run: standalone RTX

This is an imported-state runner on Windows WDDM. The model receipt, exported attention state,
matching greedy reference, drafter and tokenized chat file are required external assets:

```powershell
.\build-rtx\strix-cuda-ds41-replica.exe MODEL.gguf `
  --receipt MODEL.receipt.json --import-state STATE.bin --ref GREEDY.log `
  --draft DRAFTER.gguf --draft-device 0 `
  --phases exact0,pressure,exact8,wforce0,spec0,exact0,chats0,schats0,chats0 `
  --steps 64 --max-rows 6 --max-positions 4096 `
  --seqs-file CHATS.tsv --chats 0 --chat-prompt 96 --chat-steps 128 `
  --qual --json RESULTS.jsonl
```

The plain options use the fast resolver, including an automatically sized arena. Imported position,
requested work and safety allowance must fit capacity. Add `--print-config` to inspect without CUDA.
For persistent `--serve SPOOL` execution and required asset preparation, follow the
[standalone command](rtx-standalone.md#run-and-persistent-worker).
Exact conversation sessions are documented in [RTX session cache](rtx-session-cache.md).

Tierstream supports verified partial stripes across multiple disks through `--weight-dirs`;
without a secondary directory it retains the model-file route. Stripe failure falls back to the model
file. Preparation, verification, read eligibility and startup hashing costs are in
[two-drive streaming](rtx-two-drives.md). This is storage configuration,
not a different numerical profile.

On a card or host too small for every expert (for example 24 GB of VRAM and 32 GB of RAM), the replica keeps the
fastest experts in VRAM, the next ones in pinned RAM and reads the rest from the model file (three-tier placement;
`--vram-total-gib` / `--ram-total-gib` size every tier from whole-device caps). File reads run several at a time by default
(`--disk-queue auto`: 4 on one drive, 6 on two, 8 on three or more; `--disk-queue 1` or `--baseline` reads one at a
time). Measured with 4 at a time on one RTX PRO 6000 with whole-device caps `--vram-total-gib 24 --ram-total-gib 32`, experts that fit neither tier read from one NVMe drive, 2 chats x 64 tokens after a 96-token prompt, warm, one binary,
6.55 / 6.75 tok/s plain / DSpark vs 5.45 / 5.37 one at a time (+20 % / +26 %), 16 at a time the same as 4, identical
tokens. Flags and tiers: [standalone RTX](rtx-standalone.md).

At such budgets the DSpark drafter usually costs more than it gives: its windows read more experts from the file than
plain decode. `--drafter auto` (the default) leaves it unloaded when experts will certainly be read from a single drive and
lets its 4.47 GB hold more experts; DSpark requests then run plain decode with the same tokens. On one RTX PRO 6000 with one
NVMe drive: 24+32 GiB 8.2 tok/s without the drafter vs 6-7.8 with DSpark, 48+32 32.2 vs 21.8, 64+32 52.2 vs 51.8; with
expert stripes on two drives DSpark wins at 24+32 (9.3 vs 7.8) and `auto` keeps it while the device expert room is below
18 GiB, as with no file tier (full card: DSpark 105-108 tok/s); at 48+32 on two drives DSpark is slower (about 21 vs 31.5
tok/s), so `auto` runs it without the drafter, and 32+32 on two drives (not measured there) also runs without it.
`--drafter on` / `off` force it.

<a id="deepseek-image-input"></a>

## Image input

The pair accepts images in OpenAI-style chat completions (`image_url` part). Start the server with
`--vision <vision GGUF>` on rank 0 and `--prefill-path device`; without the flag nothing is loaded. Measured numbers,
limits and the data path: [image input](../../engine/vision.md).

<a id="how-fast"></a>

## Measured results: the pair

### Strix Halo decode

These Strix Halo measurements use Radeon 8060S graphics, 128 GB per node and factory power limits.

Measured on `697e0a9296`, 2026-11-30. FAST with default settings. One HTTP request (C1), up to 256 greedy
output tokens, after warm-up. Decode rates exclude time to first token (TTFT). Each triplet follows the
listed prompt lengths.

| Model | Hardware | Content | Drafting | Prompt (tokens) | Default (tok/s) | Plain (tok/s) |
| --- | --- | --- | --- | --- | ---: | ---: |
| DeepSeek V4.1 Flash | USB4 pair | Code | DSpark | 1,796 / 6,348 / 21,249 | 60.2 / 54.4 / 59.1 | 24.6 / 24.6 / 24.6 |
| DeepSeek V4.1 Flash | USB4 pair | Prose | DSpark | 1,745 / 6,260 / 24,151 | 50.7 / 52.6 / 54.2 | 24.7 / 24.4 / 24.5 |
| DeepSeek V4.1 Flash | USB4 pair | Chat | DSpark | 1,716 / 6,601 / 24,778 | 31.8 / 31.7† / 35.4 | 24.7 / 24.7† / 24.7 |

† DeepSeek chat at 6,601 prompt tokens emitted 245 tokens.

### Strix Halo prefill

Measured on `42fd3c3f7e`, 2026-11-30. FAST with default settings except where marked TURBO. Measured
pairs used host-only USB4 transport with the 2bq layout. CLI rows at 32,500 tokens come from one run.
HTTP runs discarded warm-up.

| Model | Hardware | Route | Profile | Prompt (tokens) | Prefill (tok/s) |
| --- | --- | --- | --- | --- | ---: |
| DeepSeek V4.1 Flash | USB4 pair | CLI (TP2) | FAST | 2,048 / 8,192 / 32,500 | 785.7 / 1,681.7 / 1,522.3 |
| DeepSeek V4.1 Flash | USB4 pair | HTTP | FAST | 1,971 | 695.7 |

On `2× Strix Halo` (`DeepSeek-V4.1-Flash-1017-Q2`), `PR-3A` eliminates the first-request prefill
spike (`431.9–464.6 → 270.9 ms`), with `long_2k` prefill measuring `633.3–634.0 tok/s` (8/8
bit-exact, `usb4 integrity: clean`).

### Strix Halo HTTP cohorts

Measured on `42fd3c3f7e`, 2026-11-30. FAST with default settings. C denotes concurrent clients. Aggregate
wall-clock tok/s include TTFT, with up to 128 output tokens per request after warm-up. Runs used short
prompts and the listed slot settings.

| Model | Hardware | Server | C1 | C2 | C4 | C8 | C16 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| DeepSeek V4.1 Flash | USB4 pair | 8 slots, 8,192 context | 37.5 | 44.7 | 48.9 | 67.0 | 67.4 |

### Earlier measurements

Sources: [published performance](../../performance.md) and [current pair defaults](production-defaults.md).

For the public fixed-prompt campaign and its results template, see [issue 116 reproduction](campaign-issue-116.md).

Pair-only rows: DeepSeek V4.1 Flash (1017 checkpoint), routed experts in the published 2-bit (Q2) GGUF, dense weights in
a 6.5-bit overlay with trellis-coded attention, shared-expert and head weights. 2 nodes, expert tensor parallel
(TP2) over USB4.

| Mode | Hardware | Prompt / context | Concurrency | Best | Typical | Build |
|---|---|---|---:|---:|---:|---|
| Greedy decode | 2 nodes | short decode benchmark, R1 | 1 | **28.333 ms/token** (35.3 tok/s; 59.5 % of calculated ceiling, 16.87 ms floor) | 2 interleaved pairs; tokens identical | `6a5604bf` |
| DSpark speculative decode | 2 nodes | 8 prompts per type, 256 tokens each | 1 | **70.6 tok/s** (code) | 41.9 (English) / 45.3 (Spanish); 50.0 over all 24 | `cab238d6` |
| Batched decode, no drafting | 2 nodes | N8 decode benchmark, all rows equal the reference | 8 | **70.24 ms/step** (113.9 tok/s aggregate, calculated; 66.2 % of calculated ceiling, 46.48 ms floor) | | `6a5604bf` |
| Device prefill (expert parallel) | 2 nodes | 1K benchmark prompt, kind unspecified | 1 | TTFT **1.954 s** | median of 4; logits bit-identical on both ranks | `6a5604bf` |
| Device prefill | 2 nodes | 8K benchmark prompt, kind unspecified | 1 | TTFT **9.757 s** | median of 3; logits bit-identical on both ranks | `6a5604bf` |
| Device prefill | 2 nodes | 16K | 1 | TTFT **20.40 s** (803 tok/s) | | `f9332f3e` |
| Device prefill | 2 nodes | 32K | 1 | TTFT **39.6 s** (828 tok/s), 2 runs | | `43086d05` + prefill defaults |
| Device prefill, exact | 2 nodes | real prompts of 2,952 / 8,192 / 11,594 / 32,768 tokens, engine, fresh process, warm | 1 | **893 / 1,165 / 1,203 / 1,285 tok/s** | 8K 7.02-7.05 s (3 runs), 32K 25.41-25.58 s (2 runs); hashes equal to earlier exact builds, both ranks equal | #584 |
| Device prefill, FAST profile `STRIX_DS41_FAST_PREFILL=1` (opt-in) | 2 nodes | same prompts | 1 | **1,037 / 1,377 / 1,425 / 1,546 tok/s** | 8K 5.95 s, 32K 21.15-21.25 s; GPU clocks per token at 8K 1.89 M vs 2.17 M exact; passes the floor-relative gate below | #584 |
| Device prefill, FAST profile (opt-in; passes the floor-relative gate below), with window drain + per-pass MoE window (default ON, bitwise) | 2 nodes | same prompts, warm run, strict ABAB 3 pairs | 1 | **1,064 / 1,422 / 1,512 / 1,648 tok/s** | vs 1,038 / 1,354 / 1,424 / 1,553 the same day without; -477.5 ms at 11,594; exact and FAST hashes unchanged, both ranks equal; the exact arm was not timed separately | #604 |
| Served, whole run | 2 nodes | 8 short prompts (17-46 tokens), 256 tokens each, greedy | 8 | **97.7-101.3 tok/s** | full-cohort steady 104.3-108.0 tok/s; the gap is the 1.28-1.38 s admission of the 8 prompts; per-request text equal in every run | #587 |
| Served, whole run, short prompts grouped (default `auto`) | 2 nodes | same 8 short prompts; also 4 | 8 / 4 | **103.29 tok/s** (102.61-103.59) at C8, 75.80 at C4 | strict ABAB, 3 tickets per arm, against 100.24 / 74.50 with `STRIX_SERVE_PREFILL_GROUP=0`: +3.0 % at C8; admission 1.35 s -> 0.68-0.94 s (2-4 device passes instead of 8); 57.5 -> 56.0 M GPU clocks per token; exact, per-request text equal | #591 |
| Server, one client, chat | 2 nodes | chat prompt | 1 | **66.9 tok/s** (code) | 34.9 tok/s (prose) | release |
| Served decode, exchanges on the shared device-waited Channel (default; `STRIX_DS41_DECODE_XPORT=communicator` rolls back) | 2 nodes | short prompt; 8K / 32K context, `--no-dspark`, strict ABAB (3 pairs at 1 / 8 chats, 1 pair at 8K / 32K) | 1 / 8 | **29.95 / 96.58 tok/s** (1 chat warm / 8 chats) vs 29.75 / 95.32; 8K 28.92 -> 29.10, 32K 28.67 -> 28.94 tok/s | ms per step 33.62 -> 33.40 (1 chat), 83.8 -> 82.8 (8 chats); GPU busy 93-95 -> 98-99 % at the same clock, so GPU clocks per token are not lower; prefill unchanged; text sha equal | #632 |
| Server, 8 chats × 128 tokens | 2 nodes | chat prompts | 1 / 2 / 4 / 8 | **41.4 / 54.0 / 59.7 / 67.9 tok/s** aggregate | | release |
| Server, 8-category short set | 2 nodes | 36-303-token prompts | 1 / 2 / 4 / 8 | | **39.88 / 61.66 / 66.53 / 74.25 tok/s** aggregate | `cab238d6` |
| Warmed server, 8-category short set | 2 nodes | same short set as above | 1 / 2 / 4 / 8 | **48.00 / 63.97 / 69.20 / 77.00 tok/s** aggregate | 64/64 IDs equal; C8 clean run (see below) | `6a5604bf` |
| Server TTFT | 2 nodes | 8K, warm server idle | 1 | **11.80 s** | **26.40 s** while 4 other streams decode; fresh-server first request 12.72 s | `cab238d6` |

**On by default** in the pair build (`6a5604bf`): shared-down fusion
(`STRIX_DS41_SHARED_DOWN_FUSED=0` to disable), split gate/up MoE prefill kernel "form 7"
(`STRIX_DS41_MOE_PREFILL=0`), exact per-site dense prefill selector (`STRIX_DS41_DENSE_SELECT=0`;
FP16 forms stay off), attention window fold / live chunks / f16 tile
(`STRIX_DS41_ATTN_WINDOW_FOLD=0` / `STRIX_DS41_ATTN_LIVE_CHUNKS=0` / `STRIX_DS41_ATTN_TILE_F16=0`),
and server warm-up + DSpark calibration (`STRIX_DS41_SERVE_WARM=0` / `STRIX_DS41_DSPARK_CALIB=0`).
Measured gains versus `69c6bdab`, with the same GPU turns, Q2 experts + 6.5-bit/trellis dense profile,
and two Strix Halo nodes using expert tensor parallel over USB4:

| Measurement | `69c6bdab` → `6a5604bf` | Change | Verification / conditions |
|---|---:|---:|---|
| Device prefill TTFT, 1K | 2.098 → **1.954 s** | −6.9 % | median of 4 |
| Device prefill TTFT, 8K | 11.090 → **9.757 s** | −12.0 % | median of 3 |
| Greedy decode, R1 | 28.873 → **28.333 ms/token** | −1.9 % | 2 interleaved pairs; tokens identical; 35.3 tok/s, 59.5 % of calculated ceiling (16.87 ms floor) |
| Six-row verify window, R6 | 54.01 → **52.70 ms/window** | −2.4 % | identical |
| Eight streams, no drafting, N8 | 71.84 → **70.24 ms/step** | −2.2 % | all rows equal the reference; 113.9 tok/s aggregate (calculated), 66.2 % of calculated ceiling (46.48 ms floor) |
| Warmed server, 8-category short set, C1 / C2 / C4 / C8 | 43.58 / 61.13 / 66.53 / 75.72 → **48.00 / 63.97 / 69.20 / 77.00 tok/s** aggregate | +9.9 / +3.0 / +2.9 / +1.7 % | token IDs 64/64 equal in every run |
| Streaming, single client | 54.67 → **58.77 tok/s** | +7.4 % | same warmed-server campaign |

Prefill uses benchmark prompts of unspecified kind; logits are bit-identical to the archived reference
on every run on both ranks. Prompt kind/context are unspecified for the short decode benchmarks.
Server: two runs per arm in both orders; one of the two new-build runs had a single prefill unit stall
of 3.8 s (cause under investigation), so C8 uses the clean run. The measured pair build supersedes
the earlier single-client serving regression: it serves faster than `69c6bdab`.

**On by default** (exact, same logits and generated ids): attention lean chunk
kernel (`STRIX_DS41_ATTN_LEAN=0` to disable), split prefill MoE kernels v2 (`STRIX_DS41_PREFILL_MOE_V2=0`), and
Engram lookahead between server prefill pieces (`STRIX_DS41_ENGRAM_LOOKAHEAD=0`). Server TTFT, one client, cache off,
cold English prompts, 2 nodes; the current-default column also includes the later default changes through PR #184:

| Prompt | Before (main #148) | These three levers | Current default (after #184) | Change vs before |
|---|---:|---:|---:|---:|
| 8,399 tokens | 10.44 s | 9.70 s (−7.1 %) | **8.29 s** | −20.6 % |
| 32,499 tokens | 36.85 s | 33.79 s (−8.3 %) | **29.77 s** | −19.2 % |
| 44,699 tokens | 53.62 s | 48.27 s (−10.0 %) | **42.72 s** | −20.3 % |

Logits and the 32 generated ids equal the published references at all three lengths. Per lever (same GPU turn or
separate turns, one load per arm): MoE v2 −5.9 / −6.9 / −8.0 %, Engram lookahead −3.3 % at 32,499 and −2.8 % at
44,699 tokens, attention lean −1.4 to −2.4 %.

Also **on by default**: the deferred decoder cone of non-final prefill pieces (`STRIX_DS41_DEFER_DECODER=0` to
disable). A long prompt's earlier pieces no longer run the decoder layers' cone; the last piece builds everything
decoding needs. Same logits and generated ids. Server TTFT, one client, cache off, cold English prompts, 2 nodes,
default profile, mean of two GPU turns per arm:

| Prompt | Lever off | Now | Change |
|---|---:|---:|---:|
| 8,399 tokens (one piece) | 8.30 s | **8.19 s** | - |
| 32,499 tokens (two pieces) | 29.90 s | **28.92 s** | −3.3 % |
| 44,699 tokens (three pieces) | 43.07 s | **40.51 s** | −5.9 % |

`--profile fast` turns on the relaxed-order MoE lever `STRIX_DS41_FAST_MOE=1`: **7.56 / 26.33 / 36.77 s** on the same
prompts, against 8.36 / 29.38 / 41.55 s for `default` in the same run (−9.6 / −10.4 / −11.5 %; build with the deferred
decoder cone, before the 32-row FAST down below). It changes logits; its quality qualification is in progress, and `default` is unchanged.
Within `--profile fast`, the relaxed MoE down projection now works on 32-row groups by default
(`STRIX_DS41_FAST_MOE_DOWN_ROWS=64` restores the previous groups; same FAST output bits). The 64-row form spilled
registers. In-app pair prefill, four alternating runs: 8.4K 7.863 → 7.533 s (−4.2 %), 32.5K 27.509 → 27.077 s
(−1.6 %); the down kernel alone is 13-25 % faster.
In `default`, dense prefill chunks of 896 rows or more now run o_b's two K-halves in one launch
(`STRIX_DS41_PREFILL_O_B_ONE=0` restores two launches; every non-NaN output bitwise equal). Server TTFT on the pair,
both run orders, same logits and generated ids: 8.4K 8.069 → 7.935 s (−1.7 %), 32.5K 27.41 → 27.18 s (−0.8 %).
The table above predates this change and was not re-measured with it.
In `default`, the lean 3 chunk attention kernel now runs compiled for 6 waves per SIMD where it pays (compressed keys
or 64 heads; `STRIX_DS41_ATTN_WAVE_CAP=0` restores the uncapped kernel; output bytes equal). Server TTFT on the pair,
mean of both run orders, same logits and generated ids: 1,999 tokens 2.722 → 2.712 s (734 → 737 tok/s, −0.4 %),
8,399 tokens 8.004 → 7.921 s (1,049 → 1,060 tok/s, −1.0 %), 32,499 tokens 27.568 → 27.503 s (1,179 → 1,182 tok/s, −0.2 %).
The table above was not re-measured with this change either.

`--prefill-rows auto` now stops at 16384-row pieces: since the deferred decoder cone, 32768-row pieces are slower on
the pair (8.01 / 28.30 / 39.94 s vs 7.94 / 27.44 / 38.98 s at 8,399 / 32,499 / 44,699 tokens, same binary, one load per
arm; 25.03 vs 24.44 s at 32,499 under `--profile fast`); an explicit `--prefill-rows 32768` still works. Under `--profile fast` / `turbo` the
D1 band (whole prompts of 4,096-32,768 tokens) now asks auto for a 32,768-row capacity when it fits (9.9 GiB of
scratch at context 36,864 instead of 5.5): a fresh in-band prompt without cache capture runs as one piece, the CLI's
execution; every other request keeps the 16384-row pieces, and EXACT is unchanged. The residual
streams now hold only this rank's rows (80 KiB per row less, 1.25 GiB at 16384-row pieces; speed neutral). Same logits
and generated ids. With both, server TTFT, one client, cache off: **7.94 / 27.73 / 38.61 s** (1,057 / 1,172 / 1,158
tok/s) in `default` and 7.05 / 24.32 / 32.95 s (1,192 / 1,336 / 1,357 tok/s) under `--profile fast` in the same run
(−11.3 / −12.3 / −14.7 %).

**FAST prefill quality gate.** The gate compares the FAST profile with exact on 1,280 teacher-forced rows (20 prompts
x 64 rows, true next-token labels, both ranks equal). A fixed dNLL limit of 0.01 cannot be met by anything at KL ~0.01 on
this engine: three null arms that only move every stream value after layer 0 by one ulp score KL 0.0094-0.0105, top-1
96.9-98.1 % and dNLL +0.011 to +0.014, failing it like the FAST arms. For labels drawn from a calibrated reference the
expected dNLL equals the KL, so the dNLL limit is set relative to this null floor: mean + 2 sd of the three nulls on the
same binary (+0.0155), with `strix-gate --dnll-rule floor` ([tools/strix-gate](../../../tools/strix-gate/README.md)).
The full profile scores KL 0.0108, top-1 97.7 %, dNLL +0.0049 and passes; its three members alone also pass the floor rule.

<a id="deepseek-rtx-pipeline"></a>

## Measured results: RTX PRO + pair (pipeline split)

**DeepSeek with the RTX PRO, pipeline split** (same model files; the RTX runs layers 0-21 with CUDA, the two nodes run
layers 22-39 and the head):

| Mode | Hardware | Prompt / context | Concurrency | Best | Typical | Build |
|---|---|---|---:|---:|---:|---|
| Batched decode, no drafting | RTX PRO + 2 nodes | 8 benchmark prompts, 48 tokens; 2 groups in flight | 2 / 4 / 8 | **60.1 / 97.5 / 137.2 tok/s** aggregate | bitwise equal to pair-only reference | pair `6525d5e8`, CUDA `463c08ec` line |
| Batched DSpark decode | RTX PRO + 2 nodes | same benchmark, controller windows | 1 / 2 / 4 | **52.4 / 91.3 / 156.8 tok/s** wall aggregate | bitwise reference gates | same line |
| Server, 8-category short set | RTX PRO + 2 nodes | short prompts, DSpark; 2 groups in flight | 1 / 2 / 4 / 8 | **43.2 / 65.8 / 77.9 / 91.7 tok/s** aggregate | token IDs equal pair-only in 32/32 requests | pair `6525d5e8`, CUDA `463c08ec` |
| Prompt reading on the RTX PRO (exact profile) | RTX PRO | 2K / 8K / 32K | 1 | TTFT **3.64 / 4.39 / 12.20 s** | | release |

The batch/serving pipeline overlaps two groups of requests: the RTX processes one while the pair processes
the other (one group for a single request). These batch/serving rows use Q2 experts, the 6.5-bit dense overlay and the separately gated expert-TP
identity; they do not use the single-request trellis-composed profile.

The single-request RTX
split is bitwise equal to the pair without the trellis sites; with trellis sites it is a declared composed
identity, checked against the pair (KL 1.7e-3), not bitwise. RTX TTFT: warm resident service, model load
excluded, up to the exported attention state handed to the import endpoint. A faster CUDA prefill profile fails
the quality gate on long prompts and is not quoted.

<a id="deepseek-standalone-rtx-results"></a>

## Measured results: standalone RTX

**Standalone RTX DeepSeek — Production.** Full DeepSeek V4.1 Flash target on an
RTX PRO 6000 (96 GB, Windows WDDM): Q2 GGUF routed gate/up **IQ2_XXS**, routed down **Q2_K**, dense **Q8_0**.
Experts use an exclusive VRAM + pinned-host cache; the target and DSpark draft share the GPU. The draft keeps
the 64 most-used experts per stage. Deferred/bounded write-backs, the CUDA-graph instantiation fix and the
warm controller default are adopted; keep-64 pruning measured **+16 %** on code with a four-row window.

| Mode | Code | English | Spanish | Calculated ceiling share |
|---|---:|---:|---:|---|
| Exact DSpark decode, warm controller + deferred write-backs, same load | **82.3 tok/s** | **87.7 tok/s** | **94.4 tok/s** | **51–58 %** of the 6.18 ms/token all-hit floor |
| Exact DSpark decode, best runs across loads | **94–95 tok/s** | **97 tok/s** | **100–101 tok/s** | **58–63 %** of the same ceiling |

Quote code throughput as **82–95 tok/s**: loads vary by up to **~10 %**, so comparisons apply within one load.
Exact gates pass for this RTX profile; equality against the pair's trellis profile is not claimed.
Prompt lengths and generated-token counts are unspecified for these latest decode measurements.

| Loading / serving work | Measured result | Status |
|---|---|---|
| Pipelined expert loading | Full load **108.7 → 61.8 s**; expert fill **83.1 → 38.0 s**, **2.25 → 6.73 GB/s**, disk-bound | **Published, on by default** ([PR #52](https://github.com/hyukudan/strix-halo-engine-lab/pull/52)); bitwise-identical placement and outputs |
| Persistent loaded worker | **8–18 s per request** on test workloads without reload; fresh-load cache reset **3.4 s** | **Published** (`--serve`, PR #52); each request bitwise identical to a fresh process |
| Window prefetch | No repeatable gain in matched warm comparisons | Exact; default off |

**Cold start, same standalone RTX profile.** Persistent worker,
tested binary `1569bce5`; runtime write-back/flush switches preserve fresh-process tokens, logits and state
(6/6 offline comparisons). These are step timings, not chat throughput or TTFT:

| Configuration | Step 0 | Mean steps 0–15 | Mean steps 16–63 |
|---|---:|---:|---:|
| Fresh load | 332.6 ms | 56.05 ms | 28.15 ms |
| Fresh load with saved residency seed | 156.0 ms | 44.67 ms | 25.66 ms |
| Worker with graph pre-capture | 11.0 ms | 33.99 ms | 27.26 ms |
| Worker, warm expert cache | 10.9 ms | 11.63 ms | 11.49 ms |

Graph pre-capture adds **1.5 s before readiness**. Prompt kind/length are unspecified for this exact-phase
benchmark. The worker, residency seed and graph pre-capture are published with
[PR #52](https://github.com/hyukudan/strix-halo-engine-lab/pull/52): the adopted exact settings (keep-64, deferred
write-backs, warm controller, decode kernel bundle and fusions) are on by default with off switches, and a no-flag run
matched the explicit configuration (all gates 64/64, identical speculation traces, 21/21 chat tokens) on a reduced
pinned cache, so that gate does not give speed numbers. The measured **82–95 tok/s** code range remains the quoted result.
Build, run and defaults: [docs/models/deepseek-v4.1/rtx-standalone.md](rtx-standalone.md).

## Every shipped DeepSeek default

The changelog of every default-on DeepSeek lever (pair and RTX) with its measured gain, exactness evidence and off
switch is in [measured gains](../../measured-gains.md); the full catalog is
[docs/optimizations.md](../../optimizations.md#deepseek-two-node) and
[docs/optimizations.md#deepseek-rtx-pro-standalone](../../optimizations.md#deepseek-rtx-pro-standalone). Pair
production defaults: [production-defaults.md](production-defaults.md). Serving:
[serving](../../serving.md).
