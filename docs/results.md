# Strix performance results

[English](results.md) · [Español](results.es.md) · [Project README](../README.md#results)

Published benchmark campaigns with their original revisions and conditions.
Prefill measures prompt processing. Decode measures token generation.
C denotes concurrent clients. Each table defines its timing interval where the record supplies it.
See the [methodology](methodology.md), [reproduction guide](reproduce.md) and
[best-on-record ledger](records/best_on_record.md), which tracks its own history by regime.

## Campaign of 2026-12-11

Strix Halo nodes (`gfx1151`, 128 GiB UMA each; pairs over two USB4 Gen3 cables), kernel `7.4.0-070400rc1-generic`,
factory power limits, `0 ms` of KFD evictions on the verified runs. The base revision is `83c6d0859b` on `main`. Rows that cite a PR
identify the measured and merged change. Historical records that carry their own revisions are identified
in the table. The published summary omits the `amdgpu.iommu_perfopt` setting.
The campaign was published in PR #1476 (`8bfd754159`).

### Qwen4-35B-A3B

One node unless marked. C1 decode is greedy and the omitted native HIP profile resolves to FAST.
The HTTP rows retain each run's published metric. The Qwen4 summary does not record the exact C8
timing interval.

| Measurement | Code | JSON | Prose |
| --- | ---: | ---: | ---: |
| C1 decode, MTP with no flags, `Q4_K` (tok/s) | 154.2 | 160.9 | 72.6 |
| C1 decode, DFlash2 with the `rot_lut4+6` target pack (16.2 GiB), TURBO (tok/s) | 154.4 *(B8)* | 161.6 *(B8)* | 90.4 *(with #1455)* |
| C8 served, `Q4_K_A8` (tok/s) | 237.2 | 238.5 | 189.1 |
| C8 served, `rot_lut4+6` under TURBO (tok/s) | 233.4 | 227.0 | 190.4 |

The C1 Edit measurements were 260.4 tok/s with `Q4_K_A8` and 273.2 tok/s with `rot_lut4+6` under TURBO.

| Measurement | Value |
| --- | ---: |
| Prefill, one node, 32K / 64K / 128K (tok/s) | 3,324 / 3,034 / 2,824 *(TURBO on `83c6d0859b`; with the MTP prefill, #1455: 3,315 / 3,134 / 2,917; FAST 2,539 / 2,408 at 32K / 64K)* |
| Prefill, USB4 pair, 32K / 64K / 128K (tok/s) | 5,150 / 5,279 / 5,137 *(TURBO on `83c6d0859b`)* |
| Prefill, pair-to-one-node ratio on `83c6d0859b`, 32K / 64K / 128K | 1.55× / 1.74× / 1.82× |
| C8 served with `rot_lut4+6`, device memory eviction time (s) | 0.00 *(17.35 GiB of page cache released)* |
| `rot_lut4+6` gate v2 verdict under TURBO | pending *(256/256 greedy parity; 0-byte row probe PASS)* |
| Routed MoE step, 16 / 32 rows, `rot_lut4+6` against `Q4_K_A8` (ms) | 56.12 / 103.58 against 60.95 / 117.33 *(microbench; 0 differing bytes)* |
| Router, two replicas, C16: aggregate / TTFT p50 / TTFT p90 | 62.5 chunks/s / 0.006 s / 7.46 ms *(p90 −14.8 % against `incumbent`; 32/32 ok)* |
| Vision tower on the GPU, one image encode (ms) | 0.54–1.51 *(shared HIP tower, cos = 1.000000; Inkling HTTP image end to end 1,027 ms)* |

### Performance changes and qualification

EXACT changes preserve the bits listed in the evidence column. FAST numerical options list their quality
checks against the reference path. Boolean controls in this table turn off with `=0`. Restore DeepSeek's
previous window cap with `STRIX_DS41_PREFILL_MOE_WINDOW_CAP=8192`.
See [per-option controls](toggles.md).

| Model | Hardware | Lever | Tiers | Measured change | Evidence | State |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen4-35B-A3B | 1 node | DFlash2 drafter HIP graph (`STRIX_DFLASH_GRAPH`) | all | 79.25 → 80.41 tok/s (+1.47 %) | Bit-exact; `captures=1`, 51/51 launches replayed | Graph #1466 merged; Qwen4 binding #1468 merged |
| Qwen4-35B-A3B | 1 node | Resident MTP verify window (`STRIX_MTP_RESIDENT_WINDOW`) | all | 90.30–90.45 → 91.58–91.59 tok/s (+1.34 %) | Bit-exact | #1471 merged |
| DeepSeek V4.1 Flash | USB4 pair | Prefill MoE window cap 16,384 rows (`STRIX_DS41_PREFILL_MOE_WINDOW_CAP`, `8192` = previous) | all | +1.09 % prefill at 32.5K | Bit-exact | #1462 merged |
| DeepSeek V4.1 Flash | USB4 pair | Trellis mix-B pack discovery beside the checkpoint | all | — | Pack provenance reported at startup | #1463 merged |
| GLM-5.3 Flash | USB4 pair | Prompt MTP trim (`STRIX_GLM_PF_MTP_TRIM`) | EXACT, FAST, TURBO | +3.23 % prefill | Bit-exact | #1461 merged |
| GLM-5.3 Flash | USB4 pair | Prefill index split (`STRIX_GLM_PF_IDX_SPLIT`) | EXACT, FAST, TURBO | +1.09 % prefill | Bit-exact | #1472 merged |
| GLM-5.3 Flash | USB4 pair | BF16 prefill wire (`STRIX_GLM_PF_WIRE_BF16`) | FAST, TURBO | see the prefill table | gate v2 PASS, 2,295 rows: replay KL 0.00002, top-1 99.87 %; free-running KL 0.00421, top-1 97.95 % | #1470 merged |
| MiniMax M3.1 Flash | USB4 pair | BF16 decode wire (`STRIX_MM_DECODE_WIRE_BF16`) | FAST, TURBO | HTTP C1 17.16 → 19.73 tok/s (+15.0 %); C8 46.94 → 48.48 tok/s (+3.3 %) | gate v2, 1,020 rows: replay KL 0.00420, top-1 99.71 %; free-running arm passes under the null floor (KL 0.422 against a one-ulp null of 0.677, top-1 83.2 % against 78.6 %) | #1474 merged |
| Hy4-flash | USB4 pair, TP2 | Exact MTP on HTTP `--tp2` (`STRIX_HY4_TP_SERVE_SPEC`) | all | 21.18 → 31.26 tok/s (+47.6 %), medians | Same tokens as `--no-mtp` | #1473 merged |
| DeepSeek V4.1 Flash | USB4 pair | Bit-exact W4A4 stream encoder in shared `moe_core` / `core`: 3D grid, `block_run8` for Q2_K / IQ2_XXS, filtered A4 division, Wave32 DPP FWHT | EXACT, FAST, TURBO | 192-expert microbench 66.36 → 46.48 ms (1.428×, 83.2 → 118.8 GB/s); W4A4 prefill 32.5K steady 1,972.7 → 2,053.5 tok/s (+4.1 %), cold step search 43.37 → 37.38 s (−5.99 s, +16.0 %) | Bit-exact: 0 / 4,718,592 crafted edge-oracle mismatches; `logits_fnv be9dbf8f6c17828c` identical | #1475 merged |
| Inkling 2 Mini | 1 and 2 nodes | `turbo-wide` preset keeps adaptive C1 depth and fast prefill attention | TURBO | +14.6 % at C16 on two nodes; +41.2 % prefill at 35K | TURBO preset | #1460 merged |

### Other flagship models

| Model | Hardware | Weights | Measurement | Value |
| --- | --- | --- | --- | ---: |
| DeepSeek V4.1 Flash | USB4 pair | `Q2.gguf` experts + trellis mix-B dense | Prefill 32.5K, EXACT | ~1,257 tok/s |
| DeepSeek V4.1 Flash | USB4 pair | same | Prefill 32.5K, FAST (A8 experts, window cap 16,384) | 1,881–1,887 tok/s |
| DeepSeek V4.1 Flash | USB4 pair | same | Prefill 32.5K, opt-in W4A4 experts (`STRIX_MOE_EXPERT_GEMM=w4a4`) with the resident code cache, `--repeat 3` | 2,038.7–2,053.5 tok/s steady *(15.83–15.94 s; cold step search 37.38 s; `logits_fnv be9dbf8f6c17828c` identical across the #1475 encoder change; earlier 1,945–1,973 tok/s)*; opt-in, changes bits against A8, gate pending; #1469 + #1475 merged |
| GLM-5.3 Flash | USB4 pair | EXL3 4.05 bpw | Prefill 32.5K, FAST | 935.9 tok/s *(tree with the GLM levers above; previous FAST receipt 580.6)* |
| GLM-5.3 Flash | USB4 pair | `fast_i4` | Prefill 32.5K, FAST | 952.5 tok/s *(same tree; +64.1 % over 580.6)* |
| MiniMax M3.1 Flash | USB4 pair | EXL3 3.06 bpw | HTTP decode, 128-token prose, no drafter, `--profile fast`, C1 / C8 | 19.73 / 48.48 tok/s *(with #1474)* |
| Hy4-flash | USB4 pair, TP2 | `Q4_K_M` | HTTP decode, `strix-serve --profile fast -- --tp2`, MTP | 31.26 tok/s *(with #1473)* |
| Hy4-flash | USB4 pair, TP2 | `Q4_K_M` | CLI, 4,096-token prompt, MTP: decode / prefill | 67.2–69.5 / 740–754 tok/s |
| Nemotron 3.5 Bolt E4B (Gemma 4 engine) | USB4 pair | `Q4_K_M` | Prefill 2K / 8K / 32.5K, FAST, opt-in pair (`STRIX_G4_PAIR=1`), cold CLI, 12-layer cut | 6,735 / 7,988 / 7,420 tok/s *(1.33× / 1.64× / 1.70× over one node; same token IDs; `32002058e6`)* |
| ERNIE 5.5 Flash Preview | USB4 pair, layer cut | — | C1 decode, `--draft auto` (DSpark, 5.08 tokens per pass on code), code / prose | 22.40 / 21.05 tok/s *(same tokens as drafting off)* |

Earlier measurements from the campaign used FAST with default settings unless specified.
Rows marked “e2e” include the full response time.

| Model | Hardware | C1 decode (tok/s) | C8 served (tok/s) | Prefill 32K (tok/s) |
| --- | --- | ---: | ---: | ---: |
| DeepSeek V4.1 Flash | USB4 pair | 77.7 *(Edit)* / 36.9 *(Prose)* | 139.8 *(Edit)* / 146.1 *(Prose)* | 1,269.1 *(warm, 32.5K, before #1462)* |
| MiniMax M3.1 Flash | USB4 pair | 26.2 *(Edit)* / 20.1 *(Prose)* | 98.8 *(Prose)* / 71.8 *(Edit)* | 680.5 *(32.5K)* |
| GLM-5.3 Flash | USB4 pair | 36.2 *(Prose)* | 72.9 *(Prose e2e)* | 580.6 *(32.5K; 8K: 616)* |
| ERNIE 5.5 Flash Preview | USB4 pair | 17.98 *(no flags, with #1456)* | 16.46 *(no flags e2e, 8 slots)* | 120.1 *(rank 0 exact, 32.5K)* |
| Hy4-flash | 1 node | 23.2 | 46.6 *(e2e, +20 % against exact)* | 688.7 *(32.5K)* |
| Nemotron 3.5 Bolt E4B (Gemma 4 engine) | 1 node | 205.6 *(2K MTP)* / 73.9 *(8K)* | 250.1 *(`--streams 8`)* | 4,345.1 *(32.5K; 2K: 4,906.9)* |
| Inkling 2 Mini | 1 node | 51.7 | 240.1 *(FAST)* / 316.5 *(TURBO)* | 1,889.2 *(35K)* |

## Campaign of 2026-11-30

### Strix Halo (HIP)

Ryzen AI Max+ 395 with Radeon 8060S, 128 GB of memory per node and factory power limits.
Pairs used USB4. Each section gives its measured revision.

#### Single-request HTTP decode

Measured on `697e0a9296`, 2026-11-30. FAST with default settings. One HTTP request (C1), up to 256 greedy
output tokens, after warm-up. Decode rates exclude time to first token (TTFT). Each triplet follows the
listed prompt lengths.

| Model | Hardware | Content | Drafting | Prompt (tokens) | Default (tok/s) | Plain (tok/s) |
| --- | --- | --- | --- | --- | ---: | ---: |
| [DeepSeek V4.1 Flash](models/deepseek-v4.1/README.md) | USB4 pair | Code | DSpark | 1,796 / 6,348 / 21,249 | 60.2 / 54.4 / 59.1 | 24.6 / 24.6 / 24.6 |
| [DeepSeek V4.1 Flash](models/deepseek-v4.1/README.md) | USB4 pair | Prose | DSpark | 1,745 / 6,260 / 24,151 | 50.7 / 52.6 / 54.2 | 24.7 / 24.4 / 24.5 |
| [DeepSeek V4.1 Flash](models/deepseek-v4.1/README.md) | USB4 pair | Chat | DSpark | 1,716 / 6,601 / 24,778 | 31.8 / 31.7† / 35.4 | 24.7 / 24.7† / 24.7 |
| [GLM-5.3 Flash](models/glm-5.3/README.md) | USB4 pair | Code | MTP | 1,695 / 6,062 / 19,829 | 42.6 / 38.5 / 39.3 | 25.9 / 25.5 / 25.2 |
| [GLM-5.3 Flash](models/glm-5.3/README.md) | USB4 pair | Prose | MTP | 1,813 / 6,377 / 24,390 | 45.7 / 41.2 / 42.9 | 25.8 / 25.5 / 25.1 |
| [GLM-5.3 Flash](models/glm-5.3/README.md) | USB4 pair | Chat | MTP | 1,781 / 6,717 / 25,017 | 39.5 / 36.5 / 32.8 | 25.9 / 25.5 / 25.2 |
| [MiniMax M3.1 Flash](models/minimax-m3.1/README.md) | USB4 pair | Code | DSpark | 1,879 / 6,281 / 20,385 | 28.1 / 29.3 / 24.1 | 26.9 / 29.0 / — |
| [MiniMax M3.1 Flash](models/minimax-m3.1/README.md) | USB4 pair | Prose | DSpark | 1,877 / 6,294 / 23,731 | 39.0 / 27.2 / 26.1 | 28.0 / 27.2 / — |
| [MiniMax M3.1 Flash](models/minimax-m3.1/README.md) | USB4 pair | Chat | DSpark | 1,852 / 6,635 / 24,360 | 27.7 / 23.2 / 22.3 | 25.6 / 23.3 / — |
| [Qwen3.8-Flash-Next](models/qwen3.8/README.md) | 1 node | Code | MTP | 1,879 / 6,486 / 21,153 | 34.8 / 55.8 / 45.9 | — / — / — |
| [Qwen3.8-Flash-Next](models/qwen3.8/README.md) | 1 node | Prose | MTP | 1,951 / 6,631 / 25,155 | 42.2 / 51.6 / 39.6 | — / — / — |
| [Qwen3.8-Flash-Next](models/qwen3.8/README.md) | 1 node | Chat | MTP | 1,921 / 7,000 / 25,835 | 37.8 / 37.0 / 37.3 | — / — / — |
| [Inkling 2 Mini](models/inkling2-mini/README.md) | 1 node | Code | Auto | 2,074 / 7,974 / 27,121 | 38.5 / 39.7 / 37.0 | 36.9 / 35.5 / 32.2 |
| [Inkling 2 Mini](models/inkling2-mini/README.md) | 1 node | Prose | Auto | 2,030 / 7,180 / 27,498 | 43.1 / 42.8 / 40.5 | 36.9 / 35.6 / 32.1 |
| [Inkling 2 Mini](models/inkling2-mini/README.md) | 1 node | Chat | Auto | 1,990 / 7,575 / 28,229 | 35.9 / 34.4 / 34.0 | 36.9 / 35.6 / 32.0 |
| [Nemotron 3.5 Bolt E4B](models/nemotron-3.5-bolt-e4b/README.md) | 1 node | Code | MTP | 1,998 / 7,036 / 23,454 | — / — / 65.4 | — / — / 35.5 |
| [Nemotron 3.5 Bolt E4B](models/nemotron-3.5-bolt-e4b/README.md) | 1 node | Prose | MTP | 1,872 / 6,534 / 24,856 | 132.4 / 119.3 / 99.9 | 72.7 / 65.0 / 63.2 |
| [Nemotron 3.5 Bolt E4B](models/nemotron-3.5-bolt-e4b/README.md) | 1 node | Chat | MTP | 1,849 / 6,902 / 25,535 | 71.9† / 63.4 / 44.2† | 48.9† / 42.2 / 30.9† |

† DeepSeek chat at 6,601 prompt tokens emitted 245 tokens. Nemotron chat at 1,849 / 25,535 prompt tokens
emitted 228 / 245 tokens. The code prompts at 1,998 / 7,036 tokens ended after 120 / 12 output tokens.
The plain arm used `--draft off`.

#### CLI decode

Measured on `697e0a9296`, 2026-11-30. CLI in FAST with default settings, one request and up to 256 output
tokens. Hy4 uses BASE as its reference. Prose prompts.

| Model | Hardware | Drafting | Prompt (tokens) | Default (tok/s) | Plain (tok/s) |
| --- | --- | --- | --- | ---: | ---: |
| [Qwen3.8-Flash-Next](models/qwen3.8/README.md) | 1 node | MTP | 2,048 / 8,192 / 32,500 | 40.6 / 48.0 / — | 23.3 / 23.8 / 23.6 |
| [Qwen3.8-27B](models/qwen3.8-27b/README.md) | 1 node | MTP | 2,048 / 8,192 / 32,500 | 51.2 / 39.0 / 39.0 | 14.2 / 13.9 / 13.1 |
| [Hy4-flash](models/hy4-flash/README.md) | 1 node | Drafter | 2,048 / 8,192 / 32,500 | 24.9 / 25.3 / 26.8 | 17.0 / 17.0 / 16.9 |

Measured on `42fd3c3f7e`, 2026-11-30. CLI in FAST with default settings, one request and up to 128 output
tokens. Hy4 uses BASE as its reference.

| Model | Hardware | Drafting | Prompt (tokens) | Default (tok/s) | Plain (tok/s) |
| --- | --- | --- | --- | ---: | ---: |
| [Qwen3.8-27B](models/qwen3.8-27b/README.md) | 1 node | MTP | 2,048 / 8,192 | 36.6 / 38.0 | 14.2 / 13.9 |
| [Qwen3.8-27B](models/qwen3.8-27b/README.md) | USB4 pair | MTP | 2,048 / 8,192 | 43.8 / 42.1 | — |
| [Hy4-flash](models/hy4-flash/README.md) | 1 node | Drafter | 2,048 / 8,192 | 23.9 / 24.1 | 17.0 / 17.0 |
| [Hy4-flash](models/hy4-flash/README.md) | USB4 pair | Drafter | 2,048 / 8,192 | 31.1 / 28.6 | — |
| [GLM-5.3 Flash](models/glm-5.3/README.md) | USB4 pair | MTP | 2,048 / 8,192 | 40.0 / 34.6 | — |
| [MiniMax M3.1 Flash](models/minimax-m3.1/README.md) | USB4 pair | DSpark | 2,048 / 8,192 | 52.0 / 44.4 | — |

Pair-to-one-node scaling with default drafting, in prompt order. Qwen3.8-27B 1.20× / 1.11×. Hy4-flash 1.30× / 1.19×.

#### Strix Halo prefill

Measured on `42fd3c3f7e`, 2026-11-30. FAST with default settings except where marked TURBO. Measured
pairs used host-only USB4 transport with the 2bq layout. CLI rows at 32,500 tokens come from one run.
HTTP runs discarded warm-up.

| Model | Hardware | Route | Profile | Prompt (tokens) | Prefill (tok/s) |
| --- | --- | --- | --- | --- | ---: |
| [Qwen3.8-Flash-Next](models/qwen3.8/README.md) | 1 node | CLI | FAST | 2,048 / 8,192 / 32,500 | 322.5 / 1,202.2 (varies) · 1,895.5 / 1,897.1 · 1,566.6 |
| [Qwen3.8-27B](models/qwen3.8-27b/README.md) | 1 node | CLI | FAST | 2,048 / 8,192 / 32,500 | 707.2 / 646.5 / 557.7 |
| [Qwen3.8-27B](models/qwen3.8-27b/README.md) | USB4 pair | CLI (TP2) | FAST | 2,048 / 8,192 / 32,500 | 908.0 / 1,057.4 / 968.5 |
| [Hy4-flash](models/hy4-flash/README.md) | 1 node | CLI | FAST | 2,048 / 8,192 / 32,500 | 822.3 / 782.3 / 735.5 |
| [Hy4-flash](models/hy4-flash/README.md) | USB4 pair | CLI (layers) | FAST | 2,048 / 8,192 / 32,500 | 818.0 / 1,354.1 / 1,326.3 |
| [DeepSeek V4.1 Flash](models/deepseek-v4.1/README.md) | USB4 pair | CLI (TP2) | FAST | 2,048 / 8,192 / 32,500 | 785.7 / 1,681.7 / 1,522.3 |
| [GLM-5.3 Flash](models/glm-5.3/README.md) | USB4 pair | CLI (TP2) | FAST | 2,048 / 8,192 / 32,500 | 721.1 / 913.3 / 634.0 |
| [MiniMax M3.1 Flash](models/minimax-m3.1/README.md) | USB4 pair | CLI (TP2) | FAST | 2,048 / 8,192 / 32,500 | 319.0 / 720.1 / 720.7 |
| [ERNIE 5.5 Flash Preview](models/ernie-5.5-flash-preview/device-pair.md) | USB4 pair | CLI (layers) | FAST | 2,048 / 8,192 / 32,500 | 368.4 / 566.4 / 594.8 |
| [Nemotron 3.5 Bolt E4B](models/nemotron-3.5-bolt-e4b/README.md) | 1 node | CLI | FAST | 2,048 / 8,192 / 32,500 | 3,969.6 / 3,888.9 / 3,487.1 |
| [Gemma 4 path](models/nemotron-3.5-bolt-e4b/README.md) | 1 node | CLI | FAST | 2,048 / 8,192 | 5,068.3 / 4,950.7 |
| [Inkling 2 Mini](models/inkling2-mini/README.md) | 1 node | HTTP | FAST | 2,280 / 9,116 / 35,170 | 1,859.6 / 2,251.9 / 1,920.9 |
| [Inkling 2 Mini](models/inkling2-mini/README.md) | 1 node | HTTP | TURBO | 2,280 / 9,116 / 35,170 | 2,131.9 / 2,441.8 / 2,076.9 |
| [Qwen3.8-Flash-Next](models/qwen3.8/README.md) | 1 node | HTTP | FAST | 2,136 | 929.0 |
| [DeepSeek V4.1 Flash](models/deepseek-v4.1/README.md) | USB4 pair | HTTP | FAST | 1,971 | 695.7 |
| [GLM-5.3 Flash](models/glm-5.3/README.md) | USB4 pair | HTTP | FAST | 2,037 | 698.0 |
| [MiniMax M3.1 Flash](models/minimax-m3.1/README.md) | USB4 pair | HTTP | FAST | 1,923 | 307.1 |
| [Nemotron 3.5 Bolt E4B](models/nemotron-3.5-bolt-e4b/README.md) | 1 node | HTTP | FAST | 2,118 | 3,634.9 |

Pair-to-one-node scaling in table prompt order. Qwen3.8-27B 1.28× / 1.64× / 1.74×. Hy4-flash 0.99× / 1.73× / 1.80×.

ERNIE used synthetic repeated-token prompts.

The Qwen Flash CLI row lists repeat values within each prompt length. At 2,048 tokens the rate varied
with page-cache residency. Pair prefill requires a measurement on the admitted deployment.

#### Additional HIP results

Measured 2026-11-30 on HIP with the Strix Halo hardware and factory power limits above.
The additional HIP rows retain their measured revisions as historical device evidence.
[Workloads and validation details](performance.md#hip-results-from-2026-11-30).

| Model or path | Result | Revision |
| --- | --- | --- |
| Nemotron 3.5 Bolt E4B (Gemma 4 engine), FAST prefill | 6,735 / 7,988 / 7,420 tok/s on the pair (`STRIX_G4_PAIR=1`), 1.33× / 1.64× / 1.70× versus one node at 2,048 / 8,192 / 32,500 tokens (cold CLI, 12-layer cut). All output token IDs matched. | `32002058e6` |
| Inkling 2 Mini, EXACT prefill | 1.53× / 1.54× pair versus one node at 9,116 / 35,170 tokens with the same chunk size. Token IDs and logits matched. | `50bac8809f` |
| GLM-5.3 Flash, KDA verify on a pair | +3.3% MTP decode throughput, 40.24 → 41.59 tok/s at 2,048 prompt tokens in FAST. The KDA change preserves EXACT reduction order. | `a069b7a8ec` |
| ERNIE 5.5 Flash Preview, EXACT pair decode | 72.1 → 65.4 ms/token at 2K with opt-in `--tp` and drafting off. Prefill at 2K took 29.8 s with the layer split and 46.3 s with `--tp`. | `d05c49dba7` |
| Paged long-context KV, HIP | Identity PASS for paged reads and decode split widths through position 131,071. | `c53a627c10` |
| Qwen3.8-27B, K/V-only prefill | Identity PASS for the tested wide, narrow, flash attention and MTP paths. | `2995761a3b` |
| USB4 GPU-direct, size routing | `usb4gpu` selects host staging through 64 KiB, two GPU rings through 1 MiB, host staging through its capacity, and mixed beyond. Applies when host staging exceeds 1 MiB. | `ce629ec233` (default), `42fd3c3f7e` (A/B) |

#### Strix Halo HTTP cohorts

Measured on `42fd3c3f7e`, 2026-11-30. FAST with default settings. C denotes concurrent clients. Aggregate
wall-clock tok/s include TTFT, with up to 128 output tokens per request after warm-up. Runs used short
prompts and the listed slot settings.

| Model | Hardware | Server | C1 | C2 | C4 | C8 | C16 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [Qwen3.8-Flash-Next](models/qwen3.8/README.md) | 1 node | `--http-batch 8` | 31.8 | 45.7 | 62.1 | 75.7 | 59.9 |
| [Inkling 2 Mini](models/inkling2-mini/README.md) | 1 node | Auto slots, 8,192 context | 29.4 | 31.5 | 38.0 | 44.3 | 50.6 |
| [Nemotron 3.5 Bolt E4B](models/nemotron-3.5-bolt-e4b/README.md) | 1 node | Cohort route | 130.3 | 122.9 | 186.7 | 214.9 | 219.3 |
| [DeepSeek V4.1 Flash](models/deepseek-v4.1/README.md) | USB4 pair | 8 slots, 8,192 context | 37.5 | 44.7 | 48.9 | 67.0 | 67.4 |
| [GLM-5.3 Flash](models/glm-5.3/README.md) | USB4 pair | Cohort route | 27.9 | 33.3 | 36.8 | 40.5 | 40.5 |
| [MiniMax M3.1 Flash](models/minimax-m3.1/README.md) | USB4 pair | 8 slots | 20.4 | 29.4 | 41.8 | 57.6 | 58.3 |
| [ERNIE 5.5 Flash Preview](models/ernie-5.5-flash-preview/device-pair.md) | USB4 pair | 1 slot, serialized | — | — | — | 16.7 | — |

### RTX PRO 6000 (CUDA)

#### Single-request HTTP decode

Measured on `697e0a9296`, 2026-11-30. RTX PRO 6000, 522 W power limit. FAST with default settings, HTTP
C1, one slot, 34,816-token context limit, and 256 greedy tokens per request after warm-up. Decode
excludes TTFT. Inkling used the executable built at `4598ff4edc`, with the same CUDA source
as `697e0a9296`. Qwen Flash used the GSQ-RCO-IQ3_S weight pack.

| Model | Content | Drafting | Prompt (tokens) | Default (tok/s) | Plain (tok/s) |
| --- | --- | --- | --- | ---: | ---: |
| [Inkling 2 Mini](models/inkling2-mini/README.md) | Code | Auto | 2,074 / 7,974 / 27,121 | 87.6 / 88.7 / 61.0 | 88.4 / 78.3 / 56.9 |
| [Inkling 2 Mini](models/inkling2-mini/README.md) | Prose | Auto | 2,030 / 7,180 / 27,498 | 96.4 / 85.2 / 60.1 | 88.5 / 79.4 / 56.6 |
| [Inkling 2 Mini](models/inkling2-mini/README.md) | Chat | Auto | 1,990 / 7,575 / 28,229 | 90.7 / 80.7 / 58.9 | 88.6 / 78.8 / 55.8 |
| [Qwen3.8-Flash-Next](models/qwen3.8/README.md) | Code | MTP | 1,879 / 6,486 / 21,153 | 134.1 / 127.9 / 130.2 | 90.9 / 93.5 / 94.7 |
| [Qwen3.8-Flash-Next](models/qwen3.8/README.md) | Prose | MTP | 1,951 / 6,631 / 25,155 | 147.4 / 155.1 / 142.9 | 99.4 / 104.0 / 85.4 |
| [Qwen3.8-Flash-Next](models/qwen3.8/README.md) | Chat | MTP | 1,921 / 7,000 / 25,835 | 138.9 / 128.7 / 121.4 | 92.0 / 88.3 / 80.3 |

#### Qwen3.8-27B CLI decode

Measured on `4598ff4edc`, 2026-11-30. Qwen3.8-27B CLI on one RTX PRO 6000, 522 W power limit. FAST with
default settings, one request, 129-token prompts and 256 greedy output tokens. Both MTP repeats matched
serial output.

| Content | Serial (tok/s) | Default MTP (tok/s) |
| --- | ---: | ---: |
| Code | 84.9 | 269.3 / 276.0 |
| Prose | 85.9 | 159.4 / 160.9 |
| Reasoning | 85.9 | 238.1 / 241.5 |

Measured on `bfc66c472d`, 2026-11-30. Qwen3.8-27B CLI C1 on one RTX PRO 6000 at 522 W, 256 output tokens.
Cells with two values show repeats. Columns identify the measured modes.

| Profile | Content | MTP + wide (tok/s) | Serial (tok/s) | MTP (tok/s) |
| --- | --- | ---: | ---: | ---: |
| FAST | Code | 287.25 / 288.62 | — | — |
| FAST | Prose | 171.07 / 171.48 | — | — |
| FAST | Reasoning | 267.44 / 267.81 | — | — |
| FAST | JSON | 590.77 / 595.22 | 84.36 | 399.02 / 397.74 |
| FAST | Edit | 838.57 / 834.97 | 85.76 | 733.10 / 729.17 |
| EXACT | Code | — | 84.07 | 276.10 / 273.92 |
| EXACT | Prose | — | 86.79 | 159.76 / 162.83 |

#### Inkling 2 Mini CLI decode

Measured on `bfc66c472d`, 2026-11-30. Inkling 2 Mini CLI on one RTX PRO 6000 at 522 W.
EXACT, one request and 256 greedy output tokens. The two repeats used `STRIX_MOE_TAIL=1`.

| Content | Prompt (tokens) | Drafting on (tok/s) | Drafting off (tok/s) |
| --- | ---: | ---: | ---: |
| Code | 656 | 178.6 / 178.5 | 102.6 / 102.4 |
| Prose | 42 | 117.1 / 117.5 | 122.3 / 122.0 |

#### RTX prefill

Measured on `bfc66c472d`, 2026-11-30. Qwen3.8-27B on one RTX PRO 6000 at 522 W. FAST4 CLI on the `large`
prefill route. Last warm repeat.

| Prompt (tokens) | Prefill (tok/s) | Time (s) |
| --- | ---: | ---: |
| 2,048 | 13,505.6 | 0.152 |
| 8,192 | 13,747.0 | 0.596 |
| 32,768 | 11,897.9 | 2.754 |

Measured on `bfc66c472d`, 2026-11-30. Qwen3.8-Flash-Next on one RTX PRO 6000 at 522 W. Warm FAST HTTP
with four server slots and the GSQ-RCO-IQ3_S weight pack.

| Prompt (tokens) | Prefill (ms) | Prefill (tok/s) | Client TTFT (s) |
| --- | ---: | ---: | ---: |
| 2,048 | 457.3 | 4,478 | 0.490 |
| 8,192 | 1,427.8 | 5,738 | 1.458 |
| 32,768 | 5,603.8 | 5,847 | 5.663 |

#### Qwen Flash HTTP cohorts

Measured on `bfc66c472d`, 2026-11-30. Qwen3.8-Flash-Next, one RTX PRO 6000 at 522 W, HTTP with four
slots, a 34,816-token context limit and up to 128 output tokens. Warm prose in each profile’s default
route. C1 is the mean decode rate for 1,024-token prompts and C8 is the aggregate rate after the last
client receives its first token.

| Profile | C1 (tok/s) | C8 (tok/s) |
| --- | ---: | ---: |
| EXACT | 76.8 | 294.6 |
| FAST | 132.2 | 610.0 |
| TURBO | 138.4 | 611.2 |

## Strix Halo tier measurements, 2026-11-25

Historical results measured on 2026-11-25 on `main` at commit `ca2de6ae8`, on AMD Strix Halo (Ryzen AI Max+ 395, Radeon 8060S, 128 GB per
node), one Release HIP build per node (GCC 15.2, HIP clang 24.0, ROCm 10.1, Linux 7.4 with the in-tree `amdgpu`). A pair
is two nodes over USB4 and runs the same binary on both. Power limits are the node defaults; the GPU clock and power were
sampled during every request: long prefills ran at 1,950–2,900 MHz and 120–150 W per node.
The profile selected the levers, and every run printed its effective configuration.
Prompts are real English text (a set of short documents plus a project document). Token counts differ by tokenizer and
are shown per row. Each engine and tier was loaded once; "a / b" are two repeats on that resident server (or two CLI
processes). Each long request started below 70 °C. A lower second value comes from one node holding a lower GPU clock
after about two minutes of sustained load; the receipts show the clock per request.
Decode is one request (B1), greedy, in the engine's default decode mode, 128 tokens after a short chat prompt unless noted.
EXACT runs repeated the same ids; FAST and TURBO rows report what their profile prints (a qualification state or the
FAST identities it applies). See [methodology](methodology.md) for measurement conditions.

| Model | Hardware | Route | Decode mode | Profile | Prompt (tokens) | Decode (tok/s) | Prefill (tok/s) | Main |
|---|---|---|---|---|---|---|---|---|
| DeepSeek V4.1 Flash | pair | HTTP served | DSpark (default) | EXACT | 1,971 / 7,994 / 30,975; decode after 344 | 57.2 / 57.7 | 2K 782 / 739, 8K 1,101 / 1,111, 32K 1,273 / 1,245 | `ca2de6ae8` |
| DeepSeek V4.1 Flash | pair | HTTP served | DSpark (default) | FAST | same | 53.4 / 53.7 | 2K 969 / 922, 8K 1,425 / 1,588, 32K 1,689 / 1,708 | `ca2de6ae8` |
| DeepSeek V4.1 Flash | pair | HTTP served | DSpark (default) | TURBO (= FAST levers) | same | — | 8K 1,444 / 1,591, 32K 1,683 / 1,710 | `ca2de6ae8` |
| MiniMax M3.1 Flash | pair | HTTP served | plain | EXACT | 1,102 / 7,791 / 30,179; decode after 508 | 27.0 / 26.9 (after 1,102: 32.6 / 28.7) | 1K 417 / 451, 8K 667 / 587, 32K 590 / 565 | `ca2de6ae8` |
| MiniMax M3.1 Flash | pair | HTTP served | plain | FAST | same | 27.1 / 26.9 | 1K 415 / 457, 8K 709 / 660, 32K 640 / 611 | `ca2de6ae8` |
| MiniMax M3.1 Flash | pair | HTTP served | plain | TURBO | same | 26.7 / 26.6 | 1K 422 / 459, 8K 709 / 662, 32K 674 / 624 | `ca2de6ae8` |
| GLM-5.3 Flash | pair | HTTP served | default | EXACT | 2,037 / 8,108 / 31,258; decode after 362 | 40.2 / 42.8 | 2K 531, 8K 629 / 604, 32K 578 / 552 | `ca2de6ae8` |
| GLM-5.3 Flash | pair | HTTP served | default | FAST (exact prefill in this run) | same | 41.1 / 41.1 | 2K 530, 8K 628 / 596, 32K 568 / 545 | `ca2de6ae8` |
| GLM-5.3 Flash | pair | HTTP served | default | TURBO (FP16 WMMA prefill) | same | 41.3 / 41.3 | 2K 718, 8K 949 / 941, 32K 879 / 854 | `ca2de6ae8` |
| Qwen3.8-Flash-Next | 1 node | CLI | plain (no MTP drafter bundle on our nodes) | EXACT | 2,048 / 8,192 / 32,500 | 20.6–22.1 | 2K 1,435, 8K 1,667 / 1,840, 32K 1,669 / 1,677 | `ca2de6ae8` |
| Qwen3.8-Flash-Next | 1 node | CLI | plain | FAST | same | 21.6–21.9 | 2K 1,673, 8K 1,865 / 1,880, 32K 1,681 / 1,663 | `ca2de6ae8` |
| Qwen3.8-Flash-Next | 1 node | CLI | plain | TURBO (= FAST levers) | same | 21.5–21.8 | 2K 1,188 (one run), 8K 1,915, 32K 1,665 | `ca2de6ae8` |
| Qwen3.8-27B | 1 node | CLI | MTP (default) | EXACT | 2,048 / 8,192 | 2K 35.2 / 35.3, 8K 25.8 / 25.0 | 2K 187–199, 8K 115–117 | `ca2de6ae8` |
| Qwen3.8-27B | 1 node | CLI | plain (`--no-mtp`) | EXACT | 2,048 / 8,192 | 2K 14.05, 8K 13.22 | 2K 195, 8K 121 | `ca2de6ae8` |
| Qwen3.8-27B | 1 node | CLI | MTP (default) | FAST (TURBO = FAST) | 2,048 / 8,192 | 2K 35.2, 8K 25.0–25.1 | 2K 188–196, 8K 115–117 | `ca2de6ae8` |
| Qwen3.8-27B | pair (TP) | CLI | MTP (default) | EXACT / FAST | 2,048 | 45.4 / 45.5 | — | `ca2de6ae8` |
| Qwen3.8-27B | pair (TP) | CLI | plain | EXACT | 2,048 | 20.22 | — | `ca2de6ae8` |
| Hy4-flash | pair (layer split) | CLI | plain | FAST (the pair always runs a batched prompt) | 4,096 / 8,192 / 32,500 | 12.3–14.0 | 4K 1,265 / 1,216, 8K 1,327 / 1,387, 32K 1,328 (one run) | `ca2de6ae8` |
| Hy4-flash | pair (TP) | CLI | plain | FAST / `exact` | 1,024 | 22.64 / 22.42 | — | `ca2de6ae8` |
| Inkling 2 Mini | 1 node | HTTP served | plain | EXACT | 2,280 / 9,116 / 35,170; decode after 396 | 23.6 / 23.6 (after 35,170: 20.9) | 2K 591 / 591, 8K 601 / 595, 32K 578 / 568 | `ca2de6ae8` |

For route-specific qualification, see [cohort serving](engine/scheduling/multi-request-cohort.md#shared-serving-decoder) and [KV precision](architecture/07-state-kv-and-recurrence.md#shared-kv-and-tier-policy).
