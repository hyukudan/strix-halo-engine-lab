# Strix Halo engine lab

[English](README.md) · [Español](README.es.md)

Strix runs local inference on AMD Strix Halo, from a single machine to a USB4 pair.
It supports CLI generation, OpenAI-compatible HTTP serving and CUDA for selected models.

[Models](#models) · [Quick start](#quick-start) · [HTTP](#http-server) ·
[Performance](#results) · [Documentation](#documentation)

<a id="models"></a>

## What you can run

<a id="hardware"></a>
<a id="discrete-gpu"></a>

### Hardware

- **AMD Strix Halo** (`gfx1151`), Linux and ROCm/HIP. The measurements below use Ryzen AI Max+ 395
  with Radeon 8060S and 128 GiB per node. A USB4 pair can split a model or run separate replicas.
- **NVIDIA RTX** with CUDA on selected routes, including RTX PRO 6000 (96 GB). A single discrete GPU
  works implicitly without requiring `devices.toml` or a device UUID; check the
  [discrete GPU guide](docs/discrete-gpu.md) for backend and asset requirements.
- **Metal** is compile-only at the reference stage. Check the [support matrix](docs/support-matrix.md)
  for route availability, validation and packaging.

### Model catalog

| Model and setup guide | Devices | Generation and serving |
| --- | --- | --- |
| [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md) | Strix node or pair | CLI, MTP HTTP, HTTP replicas and paired prefill |
| [Qwen3.8-Flash-Next](docs/models/qwen3.8/README.md) | Strix node or pair, RTX | CLI and HTTP with route-specific assets |
| [Qwen3.8-27B](docs/models/qwen3.8-27b/README.md) | Strix node or pair, RTX | CLI and dense cohort HTTP |
| [DeepSeek V4.1 Flash](docs/models/deepseek-v4.1/README.md) ([1214 `rot-lut` S2](https://huggingface.co/hyukudan/DeepSeek-V4.1-Flash-1214-strix-rotlut-S2) · [1214 `K2+K1` 74 GiB](https://huggingface.co/hyukudan/DeepSeek-V4.1-Flash-1214-strix-k2k1-74g)) | Strix node or pair, RTX standalone | Single-node & pair CLI/HTTP, RTX CLI and persistent worker |
| [MiniMax M3.1 Flash](docs/models/minimax-m3.1/README.md) | Strix pair | CLI and cohort HTTP |
| [GLM-5.3 Flash](docs/models/glm-5.3/README.md) | Strix pair | CLI and cohort HTTP |
| [ERNIE 5.5 Flash Preview](docs/models/ernie-5.5-flash-preview/device-pair.md) | Strix pair | CLI and HTTP |
| [Hy4-flash](docs/models/hy4-flash/README.md#how-to-run) | Strix node or pair | CLI, single-node HTTP, layer-split HTTP and one-slot TP2 HTTP |
| [Inkling 2 Mini](docs/models/inkling2-mini/README.md) | Strix or RTX node, replicas | CLI and HTTP |
| [Inkling 2 Small](docs/models/inkling2-small/README.md) | Host | Checkpoint inspection |
| [Nemotron 3.5 Bolt E4B](docs/models/nemotron-3.5-bolt-e4b/README.md) | Strix node, opt-in pair prefill | CLI and single-node HTTP |
| Nemotron-Labs-Cascade-3-30B-A3B (`31.6B/3B`) | Strix node or pair TP2, RTX | CLI (`bf16`/`fp16`/`q8_0`/`int4`/`FP8`/`NVFP4`), `--moe-iu4-turbo` / `--iu4-dense-turbo` |
| [MiniMax H3](docs/models/minimax-h3/README.md) and [H3-Image](docs/models/minimax-h3/image-pair.md) | Strix node or pair, RTX (`sm_120a`) | Audio, video and image generation (`strix-h3-image`, `strix-h3-image-cuda`) |

Hy4 HTTP `--tp2` uses one process per rank and one serving slot. Merged PR #1473 enables
exact MTP on this route when the pack admits it. Use `--no-mtp` or `STRIX_HY4_TP_SERVE_SPEC=0`
to restore target-only TP2 serving. See the [TP2 launch and restrictions](docs/models/hy4-flash/README.md#pair-launch).

## Quick start

### 1. Install or build

For prebuilt Linux (`.deb` / `.rpm` / `.tar.gz`) and Windows CUDA packages, plus GPU group access (`/dev/kfd`,
`/dev/dri`), follow the [installation guide](docs/install.md). In Linux packages, the `strix` CLI ships in
`strix-core` (without pulling `python3-numpy`), `/etc/strix/serve.toml` uses flat root keys matching
`strix-serve --serve-config`, and the default `strix.service` unit reads `/etc/strix/strix.env`. To build from
source on a Linux Strix Halo node (ROCm/HIP, CMake 3.24+, C++20 compiler, Ninja, OpenSSL headers):

```bash
git clone https://github.com/hyukudan/strix-halo-engine-lab.git
cd strix-halo-engine-lab
export ROCM_PREFIX=/opt/rocm/core-10.1
export PATH="$ROCM_PREFIX/bin:$PATH"
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_HIP_ARCHITECTURES=gfx1151 \
  -DCMAKE_HIP_COMPILER="$ROCM_PREFIX/bin/amdclang++" \
  -DSTRIX_ENABLE_HIP_RUNTIME=ON -DSTRIX_USE_OPENSSL_SHA256=ON \
  -DSTRIX_ENABLE_EXPERIMENTAL_Q4K_A8_RUNTIME=ON
ninja -C build strix-tokenize strix-hip-decode-token strix strix-serve
```

Check your device environment and registered models before loading weights:

```bash
./build/strix doctor
./build/strix models list
```

### 2. Prepare weights (Qwen4-35B-A3B example)

If you already have a converted `qwen4-35b-a3b-q4_k.gguf` and its `MTP/qwen4-35b-a3b-mtp-1207-q8_0.gguf` sidecar,
skip straight to [step 3](#http-server). Otherwise, expand the conversion steps below (requires Python 3, NumPy
and the Hugging Face `hf` CLI):

<details>
<summary>Build Qwen4-35B-A3B GGUF and MTP sidecar from upstream BF16</summary>

Download the BF16 release at the revision used by the conversion fixtures. Use `--plan-only` to check sizes before
writing the GGUF.

```bash
hf download Qwen/Qwen4-35B-A3B --revision 849378c8db0d4537b7c6731738147378729d8920 --local-dir HF_DIR
python3 tools/qwen4/convert.py HF_DIR qwen4-35b-a3b-q4_k.gguf --pack q4_k --plan-only
python3 tools/qwen4/convert.py HF_DIR qwen4-35b-a3b-q4_k.gguf --pack q4_k
```

Automatic MTP requires the **qwen4-1207** sidecar in `MTP/` beside the GGUF. Build a Q8_0 template
from the checkpoint and re-layout the published weights with shared tensor verification. The engine
checks size and SHA-256 against the [registered identity](include/strix/qwen35/mtp/mtp_draft_profiles.hpp).

```bash
python3 tools/qwen4/convert.py HF_DIR unused.gguf --pack q8_0 --mtp-only --mtp-out mtp-template.gguf
hf download unsloth/Qwen4-35B-A3B-GGUF MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf --local-dir upstream-drafter
mkdir -p MTP
python3 tools/qwen4/mtp_relayout.py upstream-drafter/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf mtp-template.gguf \
  MTP/qwen4-35b-a3b-mtp-1207-q8_0.gguf --target qwen4-35b-a3b-q4_k.gguf
printf '%s  %s\n' ba542b5c2c3e7809faf292d334530c95cfff6e5ebf9cd3eecdea1302df874822 \
  MTP/qwen4-35b-a3b-mtp-1207-q8_0.gguf | sha256sum -c -
```

</details>

<a id="http-server"></a>

### 3. Serve over HTTP and open the Web Dashboard

Start the OpenAI- and Ollama-compatible HTTP server with the unified `strix-serve` shell (or `strix serve`).
Every HTTP model server and `strix-router` serves a built-in, zero-dependency **Web Dashboard** at
`http://127.0.0.1:8080/` (and `/dashboard`) with live tok/s, TTFT, UMA/VRAM memory, slot occupancy, speculation
acceptance, cluster transport and an interactive chat playground.

For Qwen4 single-node tiled MTP, provide a plain-text `calibration.txt` producing at least 17 tokens once at startup
(`--prompt-ids` accepts both comma-separated `1,2,3` and space-separated `1 2 3` token IDs):

**Terminal 1 · Server**

```bash
./build/strix-tokenize qwen4-35b-a3b-q4_k.gguf plain calibration.txt > calibration.ids
./build/strix-serve --model qwen4-35b-a3b --backend hip \
  --asset qwen4-35b-a3b-q4_k.gguf --bind 127.0.0.1 --port 8080 \
  -- --prompt-ids calibration.ids --generate 64
```

**Terminal 2 · Client / Dashboard**, after the server listens:

```bash
# Open http://127.0.0.1:8080/ in a browser for the live Web Dashboard, or query the API:
curl --fail-with-body http://127.0.0.1:8080/api/status?detail=1
curl --fail-with-body http://127.0.0.1:8080/v1/capabilities
curl --fail-with-body http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Hello"}],"max_tokens":64}'
```

The server tokenizes each request and applies the chat template. See the
[HTTP API and request fields](docs/engine/serving/serving.md#chat-requests).

### Single-shot CLI generation

Save your prompt as `prompt.txt`. The target-only CLI command works without a sidecar; drop `--no-mtp` (with at least
17 prompt IDs) to enable the installed drafter.

```bash
./build/strix-tokenize qwen4-35b-a3b-q4_k.gguf plain prompt.txt > prompt.ids
./build/strix run qwen4-35b-a3b --backend hip --asset qwen4-35b-a3b-q4_k.gguf \
  -- --prompt-ids prompt.ids --generate 64 --no-mtp
```

## Execution profiles

| Profile | Selection |
| --- | --- |
| `exact` | Bitwise engine reference. Hy4 names its device reference BASE. |
| `fast` | Qualified options that improve performance in the admitted regime. |
| `turbo` | FAST plus additional options that pass the TURBO gate and improve on FAST in their regime. |
| `quality` | Opt-in model-defined quality mode. The shared resolver adds declared loop depth to an EXACT or FAST base. Some native family tools expose a separate quality pack. |

Both `fast` and `turbo` only turn on bit-changing optimizations after passing `gate v2` on held-out
text against the same engine's `exact` reference (and an evaluation-order null). See
[docs/methodology.md](docs/methodology.md) for the full class and window rules.

| Gate v2 base bar (vs. `exact`) | `fast` | `turbo` |
| --- | ---: | ---: |
| KL divergence (max) | `0.02` | `0.12` |
| Top-1 agreement (min) | `93%` | `85%` |
| ΔNLL vs. `exact` (max, nats/token) | `0.01` | `0.06` |
| MoE free-running route flip ratio vs. null (max) | `1.5×` | `3.0×` |

In `fast`, a single-window catastrophe guard also rejects any window with KL above
`max(0.06, 3 × mean null KL)` or top-1 agreement below `85%`; anything that passes `fast` belongs
in `fast`, so `turbo` only adds levers that trade a bounded extra margin for measurable speed over
`fast`.

The TOML preset applies when a launcher resolves the profile. A route with native resolution
delegates to the engine. Supply an explicit profile to compare runs under the same policy.

| Model | TOML preset | Omitted profile in the entry point |
| --- | --- | --- |
| Qwen4-35B-A3B | EXACT | HIP `strix run` and `strix-serve` select EXACT. Native HIP selects EXACT for a recognized target and falls back to FAST for unidentified assets. |
| Qwen3.8-Flash-Next | FAST | Native HIP decode and HIP `strix run` / `strix-serve` resolve FAST. |
| Inkling 2 Mini, ERNIE 5.5 Flash Preview | FAST | FAST in the admitted launcher routes. ERNIE HIP delegates to the native resolver. |
| DeepSeek V4.1 Flash, MiniMax M3.1 Flash, GLM-5.3 Flash, Qwen3.8-27B, Hy4-flash | FAST | FAST when resolved through their launcher presets. |
| Nemotron 3.5 Bolt E4B | FAST | Launcher preset FAST. Native Gemma 4 tools resolve EXACT when omitted or with `--profile default`. |

### Inspect effective configuration

Add `--print-effective-config` (or its alias `--print-config`) to the launch command. For `strix run` and `strix-serve`,
place it before `--` and keep the same asset and family arguments. Inspect the resolved profile,
weights, KV policy and drafter, then use `/v1/capabilities` to verify serving behavior after startup.
See the [CLI reference](docs/getting-started/strix-cli.md), [controls](docs/toggles.md) and
[quality and adaptive depth](docs/quality/adaptive-depth.md).

## Results

Selected measured results on Strix Halo (HIP, factory power limits, USB4 pairs) from the 2026-12-11 campaign and on
NVIDIA RTX PRO 6000 (CUDA, 522 W power limit) from the 2026-11-30 campaign. Rates are workload-specific. C1 is one
client, C8 is eight concurrent clients.

### Latest verified highlights (2026-12-23, `main` @ `cd80fd8fcd`; prior rows 2026-12-21 + `TierStream` @ `9aad974`)

The updated Hy4.1 results below compare profiles on real hardware. TURBO NVFP4 changes numerical precision.
Parity checks apply only to the configurations identified in each row.

| Model | Hardware | Profile / workload | Decode (tok/s) | Prefill (tok/s) | Key notes |
| --- | --- | --- | ---: | ---: | --- |
| **DeepSeek-V4.1-Flash-1214** (`550.7B` `b17`) | **RTX PRO 6000** (`3× NVMe`) | `T=0.6` (`wp`) / `C=1` warm spec / `C=2` warm spec / `C=8` warm plain | **37.57 / 73.72 / 88.38 / 79.90** | **40.62 / 532.49 / 551.40 / 535.11** *(8K; `C=8` spec `573.08`)* | `8,448/8,448` exact; `dg_load` `8.04–8.95 GB/s` (`2.6–3.5×` vs `1× NVMe`); `94.7%` landings promoted |
| **DeepSeek-V4.1-Flash-1214** (`550.7B` `b17`) | **RTX PRO 6000** (`1× NVMe`) | `T=0.6` (`wp`) / `C=1` warm spec / `C=2` warm spec / `C=8` warm plain | 20.93 / 68.07 / 80.54 / 49.52 | 15.86 / 227.63 / 249.27 / 217.81 *(8K)* | `8,448/8,448` exact; `dg_load` `2.55–3.16 GB/s`; `deferred` beats `base` across `C=1/2/8` |
| **DeepSeek-V4.1-Flash-1214** (`550.7B` `b17`) | **1× Strix Halo** | `8K` warm `--no-dspark` / `--dspark` (`exact` / `turbo`) | **14.23** / 7.87 / 7.99 | **259.30** / **246.97** / 246.80 | `128/128` exact; `+32.6%` warm pf vs prior `1× DSpark`; `33` misses plain |
| **DeepSeek-V4.1-Flash-1017** (`Q2.gguf` + `DSpark-MXFP4`, **2× Strix Halo**) | **2× Strix Halo TP2+EP2** (`fast`, HTTP, `usb4gpu`) | `BATCH_ROWS=64` + `bf16` wire + `BURST_ONE_PASS=1` (`128t`); SoT (`--slots 8 --context 4096`, `strix.skeleton: "on"`, 6 branches, `cd80fd8fcd`) | **`50.62`** (`C=1`) · **`111.70`** (`C=8`) · **`113.37`** (`C=16`) · **`141.61`** (`C=32`) · **`171.01`** (`C=64` HTTP; **`188.5–196.6`** pure dec) · SoT: **`85.72`** dec / **`64.56`** eff (`15.19 s`, `2.21×` dec / `1.69×` wall vs `26.73 s`, `38.31` eff / `38.76` dec) | *`2,053.5` EP W4A4; TP W4A4 merged (`1e1ebfa92b`), live gate pending* | `MATCH C1`; `dispatch members=64 rows=640 waiting=0`; `3.0×` expert reuse vs `C=8`; `+18.9%` `C=64` HTTP; SoT `cached=74/74` (`planner_ms=3,748 ms`); `clean` USB4 |
| **DeepSeek-V4.1-Flash-1214** (`550.7B` `b17`) | **2× Strix Halo EP2** | `8K` (`8,148t`) cold/warm `C=1 exact --no-dspark` / `C=2 exact` / `C=8 exact` (P0–P5 + `TS 9aad974`) | **20.54 / 14.61 / 11.69** *(pure dec: **`~40.1` `C=2` / `~111.0` `C=8`**)* | **`699.6–704.6`** (`C=1`) · **`721.6–730.8`** (`C=2`) · **`719.6–728.4`** (`C=8`) | `1,280/1,280` exact; `clean` USB4; **`5,824–5,837` res/rank** (`3` warm misses!); DSpark auto-off at `C=1 --native-experts`; `TS P0-1` `promote_prompt` SIGSEGV fixed |
| **Muse-Glimmer-1.5-30B** (`NVFP4`) | **RTX PRO 6000** | Plain / Pooled / Peak (`DF_B=16`) / `C=8` | **80.0** / **183.3** / **691.5** *(512t)* / **364.9** | **11.6K** *(3.1K)* | `4/4` bit-exact `Plain==B16==B24`; `NVFP4 SplitK` + CUDA fusions (`+56.9%` pooled) |
| **Muse-Glimmer-1.5-30B** (`INT4`) | **RTX PRO 6000** | Plain / Pooled / Peak (`DF_B=16`) / `C=8` | **79.8** / **170.4** / **455.6** *(512t)* / **243.4** | **7.2K** *(FP8=1)* | Shared `W4A8` + `DF_B=24` (`454.2` peak); `4/4` & `8/8` bit-exact vs baseline |
| **Muse-Glimmer-1.5-30B** (`INT4`) | **1× / 2× Strix Halo TP2** | `1×` `DF_B=16` (`128t/256t`) / `2×` `DF_B=16` (`128t/256t`, `turbo`, `COMPACT_WIRE=bf16|int8` + `LOCAL_PEAKS=1` + `inline_propose`, `64db5fef3bd`) / `C=8` `agg_e2e`; `IU4A4=1` + `ALIGNED_BODY=1` | **110.28 / 121.77** (`1×`, `118.98` `128t IU4A4`) · **`172.36`** (`2× bf16+lp=1`, `74.26 ms/c`, `128/128` exact!) · **`167.08`** (`2× int8+lp=1`, **`69.65 ms/c`**) · `2K/4K/8K 256t`: **`41.37 / 78.05 / 86.49`** (`1.46–1.66×` wall vs `1×`) · `59.61` (`C=8`, `sum_dec 436.3`) | **`747.48` (`2K`) / `720.01` (`4K`) / `695.72` (`8K`)** (`1×` `IU4A4`) · **`1,209.45` (`2K`) / `1,152.03` (`4K`) / `1,132.08` (`8K`)** (`2×` `IU4A4`) | `41/41` exact greedy parity; `clean` USB4 (`-47.1%` RTs `221→117`, `-48%` host pieces); beats `ROCm/plasm#103` (`151.3 / 554.3`) by **`+13.9%` dec & `2.18×` pf** *(even w/ `thunderbolt.clx=Y`)* |
| **GLM-5.3-Flash** (`EXL3 4.05bpw`) | **2× Strix Halo TP2** | HTTP `2K/8K` `exact` / `fast` (`bf16`) / `turbo` (`i8b64` fused); `--slots 32 --cohort`; `usb4-host-2x1x40+direct` `turbo` def (`be5c3dfef6`) | 30.87–32.69 / 33.21–32.46 / **32.77–33.75** · `turbo C=8:` **52.69** · `exact plain C=16/32:` **50.71 / 54.65** · `2x1x40+direct:` `26.36` (`2K`) / `25.75` (`6.5K`) | 568–657 / **825–992.6** / **820–986.9** · `2x1x40+direct:` `500.7→`**`550.4`** (`2K`, **`+9.9%`**) / `520.1→`**`633.8`** (`6.5K`, **`+21.9%`**) | `post_expand_packed` bitwise exact (`64M` pairs); `−54.2%` USB4; `idx0_match_C1=True`; `turbo C=16/32` declined `burst-one-pass` (`glm-no-exact-chunked-mtp-bootstrap`); `PF_2K` (`1,993t`) / `PF_6.5K` (`6,393t`) `clean` USB4 |
| **MiniMax-M3.1-Flash** (`EXL3 3.06bpw`) | **2× Strix Halo TP2** | Plain `2K/8K` `exact` / `fast` / `turbo` (`i8b64`); `DSpark turbo` JSON | 23.4 / 23.5 / **27.8** (`2K`); **38.81** (`DSpark`) | 686.8 / **775.5** / **776.0** (`8K`, `640.4` `2K`) | `clean` USB4; `−57.3%` USB4 (`turbo` plain); native GPU vision wired |
| **Qwen3.8-Flash-Next** (`Q4_K_XL`) | **1× Strix Halo** | `2K/8K` `exact` / `fast` / `turbo` (`T2048`/`T8192`) | **24.41–24.70** | `1,023–1,029` / **1,794–2,065** / **1,805–2,176.6** | Auto-prefill qualification fixed with `ROCR_VISIBLE_DEVICES=0`; `+13.7%` `8K` pf, `+11–19%` dec |
| **Qwen4-35B-A3B** (`Q4_K`) | **1× / 2× Strix Halo** | `1×` `C=1` DFlash2 / `C=8` prose / `32K` pf; `2×` `32K` pf | **157.5 / 156.4 / 67.5** / **214.5** | **3,680.2** (`1×` turbo) / **5,249.6** (`2×` turbo) | `64/64` & `256/256` exact parity; `clean` USB4 |
| **Qwen4-35B-A3B** (`Q4_K`, `nvfp4-a8` AR) | **RTX PRO 6000** (`sm_120a`) | `exact` / `fast` / **`turbo` (`qwen4-1207` MTP `K=5/7` `98K/64K` `min_p=0.70`, `nvfp4-a8-v1` + 0-env PF)** | **`349.5` agg** (`turbo` MTP `K=5`) · **`448.8` reas** (`exact K=7`) · **`202.3`** (`turbo` AR) | **`28,465` (`2K`) · `27,599` (`8K`) · `25,674` (`32K`)** | **Beats Strata 5090 `24,576` PF by `+12.3%`**; **`5,120/5,120` exact `turbo` MTP** (`ba542b5c` exact); `284.7` prose / `340.0` code / `429.1` JSON |
| **Qwen3.8-27B** | **1× / 2× Strix Halo** | `1×` `8K` FAST / `2× TP2` `2K/8K` FAST (`INT8_G256`) | **36.24** (`1×`) / **53.79 / 50.39** (`2×`) | **629.7** (`1×`) / **882.8 / 1,022.5** (`2×`) | `128/128` exact; native GPU vision wired |
| **Hy4-flash** | **1× / 2× Strix Halo** | `1×` `32.5K` / `2×` TP2 ring `4K/8K` / `8K` layer-split | **28.40** (`1×`) / **43.25** (`2× q8_0`) | **812.8** (`1×`) / **1,032–1,044** (`1.85×`) / **1,364.4** (LS) | Exact `logits_fnv64` & `ids_md5`; zero `LinkMux` race; native GPU vision wired |
| **Hy4.1-flash-INT4** (DFly2 v4.1) | **RTX PRO 6000** (`sm_120a`) | [FAST / TURBO NVFP4](#hy41-flash-int4-on-rtx-pro-6000) | Sparse `p=2832` 186.86 / **195.94** · short `p=68` **190.07** / 188.70 · plain C1 ~85.4 / **98.65** | FAST `p2048` **7,694.8** (266.16 ms) | TURBO saves 2.7–3.2 GiB net VRAM and adds 0.89 s at load |
| **Hy4.1-flash-INT4** (`DFly2 v4.1`) | **1× / 2× Strix Halo TP2/DP2** (`usb4auto`) | `1×` `S1-v2+S2+S3+S4` + `Q8 Win32` + no-`kb_pad` + `CONCAT=2` + `GLU_A8=1` + `GATE_BF16` + `TC=4` + **`STRIX_HY4_DFLY_IU4=1`** (bottlenecks/head preserved; opt-in **`W4A4 iu4 + BF16 Exact 64×256`**, `768 CTAs + 4-blk prefetch`, `+0.07 GiB`) · `2×` `AR85 + Sharded DFly2` (`lc_slot_scale[n+j]`) + **async pinned `ring` `W=1056`** (`0-ULP` BF16 teacher, cross-range HC fusion) / `DP2` (`0 B` wire, `PR-2a/2b`) | **`1× TURBO W4A4: HTML 48.75`** (`+3.1%` vs `47.3`) · **`Code 48.97`** (`IU4=1` peak **`49.79`**, `E=5.292`) · **`Prose 30.85`** (`+13.2%`) · **`1× TURBO JSON 42.35`** (`41.59` w/ `rank_head` IU4) · **`1× C32: 59.4`** (`Win32`) · **`2× TP2 TURBO: Code 77.2` / `HTML 68.0` / `JSON 58.3`** (`W4A4+HILO`: **`Code 60.5 / JSON 52.9`**) · **`2× DP2` (`--mtp off`): `C2: 33.8` / `C4: 46.8` / `C8: 61.4` (`91.3` pure) / `C16: 74.8` (`124.0` pure)** | **`908.0`** (`1× 2K 0-ULP`) · 1× Strix Halo (`gfx1151`, ROCm 10.2) FAST `p2048` **1,040.1 median / 1,041.7 best** (prior 1,024.3, W4A4 `PB=8` ≤120 VGPRs, `HILO=1`) · **`1,542.4`** (`2× ring 2K 0-ULP`) · **`1,663.3`** (`2× ring 2K W4A4+HILO`, **`W=1056: 1,231.3 ms` active / `1,239.8 ms` raw**, `1.92×` vs `1× R=1024`) · `DSA 32K: −23.5%` | **Beats `1× DGX Spark` on 7/7 workloads** (`1.85×` `1× Strix` on Code); **`99.8%` of `R=1024` Window 1 compute floor**; `DP2` scales `2.000×` vs `1×(C/2)` (`0 B` wire); `AR85`: `128→85` joins, `253 KiB`; `W4A4` `KL=0.0076`, `32/32` exact, verify **−7.0%** vs native; `ids_equal=1` `128/128`; `clean` USB4 |
| **Nemotron-Labs-Cascade-3-30B-A3B** (`31.6B/3B`) | **RTX PRO 6000** | `BF16` / `FP8` (`fast`) / `NVFP4` (`turbo`, `17.1 GiB`) + shared `moe_grouped_csr` | 188.5 / **357.7** / **513.2** *(live **538.7**)* | **20.7K** (`BF16`) / **32.6K** (`FP8`, `2.04×`) / **30.0K** (`NVFP4`, `2.72×`) *(2K)* | `0.000` Graph vs Eager; `memcheck 0 err`; `16/16` NVFP4 greedy match; `1.72×` RTX 5090 `313 tok/s` |
| **Nemotron-Labs-Cascade-3-30B-A3B** (`31.6B/3B`) | **1× / 2× Strix Halo TP2** | `1× int4` (`W4A16` / `full IU4`) / `2× TP2` (`tp_split` / `ep_experts full IU4`, `i4b64`, `2-stream AR`) | **93.81** (`1×`) · **132.13** (`2× tp_split`) · **122.59** (`2× ep_experts`) | **3,295.6 / 5,392.8** (`1×`) · **6,949.6 / 7,055.3** (`2× 2K/8K IU4`) | `clean` USB4 (`675` pcs); `0.000` parity; `2-stream AR` (`+353–413` tok/s, `−63.5 ms` @ 8K); `2×` beats `1× Spark` (`60–78.5`) by `+68–120%` dec |
| **MiniMax-H3-Image** (`int8-convrot` + FP16 VAE) | **RTX PRO 6000** (`sm_120a`) | `1024²` / `2048²` / `4096²` (`6`-step PDD, `--fast-sparse`, `23.4–26.1 GB` VRAM) | — | — | **`0.92 s` / `3.19 s` / `14.60 s` DiT (`15.84 s` w/ VAE)**; `cos 0.99997`; **`3.7×` / `1.79×`** vs RTX 5090 ComfyUI |
| **MiniMax-H3-Image** (`int8-convrot` + ComfyUI TE) | **1× / 2× Strix Halo** | `1024²` (`1× BN=256` / `2× i4`) · `2048²` `--fast-sparse` (`1×` / `2× i4`) | — | — | **`12.49 s / 10.11 s`** (`1024²`, `0.74 s/step` `2×`) · **`34.06 s / 23.47 s`** (`2048²`, `2.73 s/step` `2×`); `clean` USB4; exit `0/0` |
| **NemoChonk-Nano-95B** (`UD-Q8_K_XL` + `MTP BF16`) | **RTX PRO 6000** (`sm_120a`) | `bf16` / **`q8_0`** (`fast`) / **`iu4`** (`turbo`, `shortlist=32K`) · `--concurrency 4/8` | 151.66 (`bf16`) · **326.74** (`fast fib K=1`) · **345.81** (`Paris K=2`) / **407.24** (`fib K=1`) · **`C=4: 836.9` / `C=8: 950.5` AR / `1,197.3` `K=1`** | **17,161.4** (`turbo 8K`, `0.48 s`, **`17,064.6` w/ MTP**) · **15,172.3** (`bf16 8K`) | **+69.6% pf, +18.4% `C=1` dec vs `coldniko` (`10,116 / 344`), +15.5% `C=8` vs `1,036.9` record**; `BM=8` + `dedup128` (`3.54 TB/s` eff); `128/128` exact |
| **NemoChonk-Nano-95B** (`UD-Q8_K_XL` + `MTP BF16`) | **1× Strix Halo** (`gfx1151`, resident) | `bf16` / **`q8_0`** (`fast`) / **`iu4` + `head=iu4`** (`fast`/`turbo`, def `chunk=4096` + `HC_F16_OUT=1`, `graph=off(c>8)` @ `b68bfc3adc`, `--concurrency 2..64`) / opt-in `iu4a4`+F6 | 24.31 (`bf16 K=1`) · **41.14** (`q8_0 K=2`) · **55.40–57.30** `C1` / **65.53** (`Paris K=1`) / **80.56** (`fib K=1`) · **`C2: 85.73` / `C4: 122.03` / `C8: 153.84` (`123.59` dist) / `C16: 242.37` (`142.13` dist) / `C32: 369.77` (`367.24` `fast` `62 tok/slot` `EXACT`; `183.77` dist) / `C64: 517.79` (`249.10` dist)** | **1,996.5** (`rep`) / **1,745.9** (`div`) · **`1,849.35` (`8K` def)** · **`16K`: `1,711.13` (`IU4A4=1`, `F5=0`, `9.57 s`; `F5=1: 1,709.10`)** · **`iu4a4 2K`: `2,107.1` (`rep`) / `2,022.8` (`div`)** · **`iu4a4 8K`: `1,903.19` (`rep`) / `1,586.54` (`div`)** | `64/64` & `128/128` exact; **`C=32` `graph=off(c>8)` HIP guard (`EXACT`)**; **`F5` OFF** (bit-exact `Token IDs` vs `F5=1`); **`C=64: 3.37×` vs `C=8` cloned (`517.79`) & `2.02×` distinct (`249.10`, `uniq/layer=112.0/512`)**; parallel LDS `dedup128` + grid-stride + `NS` unroll; `clean` USB4 |
| **NemoChonk-Nano-95B** (`UD-Q8_K_XL`, **TP2 / `window_ring` / DP2**) | **2× Strix Halo** (`usb4gpu` TP2 def / `usb4auto` `window_ring` / **DP2 `0 B` wire**) | `turbo` (`iu4` + `head=iu4`, `27.1 GiB/rank` TP2 / `50.9 GiB/rank` ring+DP2, def `OVL+SKV+MAP+HC_F16`) · opt-in `STRIX_NANO_PF_WINDOW_RING=1` | **`136.96`** (`struct K=2`, `+5.85%` vs `129.39`) · **`111.61`** (`fib K=1`, **`109.91`**, `+45.8%` vs `1×`) · **`91.38`** (`Paris K=1`, `77t`) · **`79.72`** (`2K K=0`, `+6.68%`) / `74.58` (`8K K=0`) · **DP2: `C2: 111.31` / `C4: 171.87` / `C8: 242.51` / `C16: 256.74`** (`0 B` wire) | **`3,399.26` (`8K` rep `window_ring`, `1.91×`) · `3,078.21` (`8K` div `window_ring`, `1.92×`) · `2,421.57` (`8K` div `fast` ring, `1.94×`) · DP2 `C4` agg `3,840.01`** · **`2,747.54` (`2K` TP2)** | **`64/64` exact vs `1×` on diverse `8K` (`3,859` uniq tok)**; **`window_ring` cuts wire `22.4×` (`2.00 GB → 89.3 MB`, `save 4.5 ms / load 6.8 ms`)**; DP2 `C4/C8/C16` `EXACT`; `clean` USB4 |
| **NemoChonk-Flash-422B** (`MXFP4` + `iu4`/`q8_0` dense, **100% resident**) | **2× Strix Halo TP2+EP2** (`usb4auto` / `usb4gpu`) | `--fast --ragged-compact --ragged-layers 16 --dense-fmt iu4 --head-fmt iu4 --hip-graphs --ep2-peer usb4gpu` + `GDP_SPLIT2=1` + `DSA_SEL_WMMA=1` + `DECODE_AR_OVERLAP=1` + def `SMALLM_TILES=1` + `COST_OVERLAP=1` (`~88.7 GiB/rank`, **full `1M` ctx fits @ `C=1`**) | **`31.33`** (`fib K=1`, **`86.8%`**) · **`29.85`** (`fib K=1`, `29.19` `64db`) · real `512t` `8K/16K/32K`: **`25.75 / 24.39 / 24.09`** (`K=2`: **`26.41`** `8K`) · `C=8 dist`: **52.83** (`42.57` `512t`) | Real unique `chunk=4096`: **`670.93` (`8K`, `+29.0%` vs `520.0`)** · **`658.35` (`16K`, `+27.3%`)** · **`634.89` (`32K`, `+24.2%`)** *(repeated `--prompt-tokens`: `793.4` `4K` / `791.6` `8K` / `772.2` `16K`)* | **100% bit-exact `512/512`** (`SMALLM_TILES=1 + COST_OVERLAP=1` vs `chunk=4096` base); `GPU_GROUPED_MOE=1`: `669.71` (`8K`, `prod_wait 8.63s`!); **beats stock `4× DGX Spark` (`~25`)**; `clean` USB4 (`prepost_misses=0`) |
| **NemoChonk-Flash-422B** (`MXFP4` + BF16/`iu4` dense, **`TierStream`**) | **RTX PRO 6000** (`sm_120a`, **`3× NVMe`** `C:+D:+E:`) | `--fast --dense-fmt iu4 --vram-total-gib 89 --lookahead 2 --weight-dirs C:\ts-stripe\flash422;D:\ts-stripe\flash422` (`prefill_chunk=2048` default, `1PASS=1`, `queue=18`; opt-in `STRIX_F422_CUDA_GRAPHS=1` & `STRIX_F422_PF_MXF8=1`; `iu4/iu4`: `8.03 GiB`, `~7,055` dev / `~6,328` host = **`70.7%` in RAM+VRAM**) | **`33.87`** (default AR, `8K` warm fox `CUDA_GRAPHS=1`, **`+10.1%`** vs `30.77`, `128/128` exact) · `fib` same-prompt: AR **`17.98`** / `K=1` `17.36` / `K=2` `16.79` (`rot-lut 2.75`: **`68.34`** AR) · *(earlier logs: `22.65` `K=2` `79.6%`, `21.77` `K=1` `90.9%`)* | **`1,495.1` (`8K`) · `1,482.8` (`2K`) · `828.9–836.4` (`8K fox`, `PF_MXF8=1`)** *(def `790.3–791.9`)* | **Full-step 92L AR CUDA Graph** (`1/126`) + **`TsPassGuard` 1-pass** + opt-in **`mxf8f6f4` FP4×FP8 PF** (`moe_gpu 3.81→3.48 s`, `disk-reads=0`) + fused MXFP4 verify + warp router + **`dg_load 9.84–11.38 GB/s`**; `1,981/1,981` `landings` **100%**; `128K` ctx = `0.97 GiB` KV; exact `Paris`/`Fib`/`fox` |
| **Inkling 2 Mini** (`2×` bit-exact defaults) | **2× Strix Halo** | `--placement pair` (`2K/8K/32K`) / `--lockstep-ep2` (`target` / `DFlash2`) | **40.73** tgt (`1.35×`) · **78.36** (`DFlash2 nat`, `1.38×`) · **70.79** (`2K`) | **2,284.2** (`2K`, `1.10×`) · **3,015.9** (`8K`, `1.34×`) · **3,225.0** (`32K`, `1.63×`) | `bit-exact` vs `1×`; `clean` USB4; graph + `attention-tp qkv` + rounded slots + parallel draft ON by default |

#### Hy4.1-flash-INT4 on RTX PRO 6000

On `sm_120a`, `--profile turbo` requests [on-load NVFP4 dense conversion](docs/optimizations.md#hy41-cuda-on-load-nvfp4-dense-conversion)
(`STRIX_HY4_CUDA_NVFP4_DENSE`). CUDA converts eligible `Q8_0` and `BF16` weights directly in VRAM.
MoE experts stay `INT4`. No pre-converted checkpoint is required.

| Decode workload | FAST (tok/s) | TURBO NVFP4 (tok/s) | TURBO VRAM used / free |
|---|---:|---:|---:|
| Sparse `p=2832`, `pos>=2048`, `ctx=8192` | 186.86 (69.4% acceptance) | **195.94** (70.9% acceptance, 0 ms capture) | 90.84 / 4.76 GiB |
| Short `p=68`, `ctx=4096` | **190.07** (`E=3.629`, 67.2% acceptance, 35 passes) | 188.70 | 90.42 / 5.17 GiB |
| Warm plain C1, `p=68` | ~85.4 | **98.65** (+15.6%) | — |

The short FAST run peaked at 194.86 tok/s before the fix. That noisy peak is excluded from the comparison.

TURBO verification took **9.60 ms** at `R=1` (−14.4% from FAST at 11.21 ms) and **17.37 ms**
at `R=8`. The corresponding verify-only ceilings are 104.1 and 460.6 tok/s.

### Strix Halo (HIP) — Single request (2026-12-11 baseline)

| Model | Hardware | Profile / workload | Decode (tok/s) | Prefill 32K (tok/s) |
| --- | --- | --- | ---: | ---: |
| Qwen4-35B-A3B | 1 node | FAST native MTP, Q4_K (code / JSON / prose); prefill FAST / TURBO | 154.2 / 160.9 / 72.6 | 2,539 / 3,324 |
| Qwen4-35B-A3B | USB4 pair | TURBO cooperative prefill (32K) | — | 5,150 |
| DeepSeek V4.1 Flash | USB4 pair | FAST (C1 edit / prose; A8 experts 32.5K; opt-in W4A4 steady 2,038.7–2,053.5) | 77.7 / 36.9 | 1,881–1,887 |
| GLM-5.3 Flash | USB4 pair | FAST EXL3 (C1 prose; 32.5K prefill; `fast_i4` 952.5) | 36.2 | 935.9 |
| MiniMax M3.1 Flash | USB4 pair | FAST HTTP (C1 edit / prose; drafting off 19.73; 32.5K prefill) | 26.2 / 20.1 | 680.5 |
| Hy4-flash | USB4 pair / 1 node | FAST HTTP TP2 MTP (31.26) / 1 node (23.2, 32.5K prefill), BASE ref | 31.26 / 23.2 | 688.7 |
| ERNIE 5.5 Flash Preview | USB4 pair | Layer cut, DSpark `--draft auto` (code / prose) | 22.40 / 21.05 | 120.1 *(exact)* |
| Nemotron 3.5 Bolt E4B | 1 node | FAST (2K MTP / 8K; 32.5K prefill) | 205.6 / 73.9 | 4,345.1 |
| Inkling 2 Mini | 1 node | FAST (C1 decode; 35K prefill) | 51.7 | 1,889.2 |

### Strix Halo (HIP) — Concurrent HTTP serving (C8)

| Model | Hardware | Profile / workload | Clients | Aggregate (tok/s) |
| --- | --- | --- | ---: | ---: |
| Qwen4-35B-A3B | 1 node | Q4_K_A8, code / JSON / prose | 8 | 237.2 / 238.5 / 189.1 |
| DeepSeek V4.1 Flash | USB4 pair | FAST, edit / prose | 8 | 139.8 / 146.1 |
| MiniMax M3.1 Flash | USB4 pair | FAST, prose (default / drafting off) | 8 | 98.8 / 48.48 |
| GLM-5.3 Flash | USB4 pair | FAST, end-to-end prose | 8 | 72.9 |
| Hy4-flash | 1 node | FAST, end-to-end, BASE reference | 8 | 46.6 |
| Nemotron 3.5 Bolt E4B | 1 node | FAST, `--streams 8` | 8 | 250.1 |
| Inkling 2 Mini | 1 node | FAST / TURBO | 8 | 240.1 / 316.5 |

### NVIDIA RTX PRO 6000 (CUDA, 522 W)

Measured in the [2026-11-30 campaign](docs/results.md#rtx-pro-6000-cuda) (`697e0a9296` / `4598ff4edc`), FAST with
default drafting, C1 greedy decode (256 tokens, excluding TTFT).

| Model | Route | Drafting | Content / prompt | Decode (tok/s) |
| --- | --- | --- | --- | ---: |
| Qwen3.8-Flash-Next | HTTP C1 (GSQ-RCO-IQ3_S) | MTP | Code / Prose / Chat (~2K–25K) | 127.9–134.1 / 142.9–155.1 / 121.4–138.9 |
| Qwen3.8-27B | CLI C1 | MTP | Code / Prose / Reasoning (129 tok) | 269.3–276.0 / 159.4–160.9 / 238.1–241.5 |
| Inkling 2 Mini | HTTP C1 | Auto | Code / Prose / Chat (~2K–28K) | 61.0–88.7 / 60.1–96.4 / 58.9–90.7 |

[Full campaigns and historical tables](docs/results.md) · [Methodology](docs/methodology.md) ·
[Best-on-record ledger](docs/records/best_on_record.md)

<details>
<summary>Historical profile comparison used by CI</summary>

See the [2026-11-25 campaign](docs/results.md#strix-halo-tier-measurements-2026-11-25) for measurement conditions.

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

</details>

## Advanced features

- **Built-in Web Dashboard and telemetry.** Every HTTP server and `strix-router` serves a self-contained dashboard
  at `GET /` and `GET /dashboard`, backed by `GET /api/status` (alias `GET /status`) and `GET /router/status`, with
  always-on TTFT/decode latency histograms and optional memory, speculation and transport status blocks.
- **Two nodes over USB4.** Choose replicas for request throughput, or a supported split for
  model capacity and cooperative prefill. [Two-node modes](docs/engine/serve/two-node.md) · [USB4 setup](docs/pair-setup.md)
- **Speculative decoding.** The target verifies proposals from MTP, DSpark, DFlash2 or token lookup
  where the route admits them. [Drafter defaults and controls](docs/engine/speculative/decode-defaults.md)
- **Weight formats.** GGUF, trellis (EXL3) and checkpoint-bound rot-lut packs have route-specific
  readers and execution bindings. [Weight formats](docs/engine/weight-formats.md) · [rot-lut packs](docs/formats/rot-lut.md)
- **Image input.** DeepSeek pair HTTP supports image parts with the matching tower. Qwen4, GLM and
  Inkling expose route-specific adapters with their own device evidence and limits. [Vision guide](docs/engine/vision.md)

## Architecture and contributing

TOML model specifications bind tensor roles and model-specific arithmetic to shared kernels, loaders,
state, scheduling, speculation and transport. To add a model, map each stage to its shared component
and include the required qualification evidence.

[Architecture](docs/architecture/README.md) · [Shared cores](docs/engine/shared-cores.md) ·
[Add a model](docs/engine/adding-a-model.md) · [Contribution rules](AGENTS.md)

## Documentation

**[Documentation hub](docs/README.md)**

- [Getting started](docs/getting-started/README.md) · [CLI reference](docs/getting-started/strix-cli.md) · [Support matrix](docs/support-matrix.md) · [Prebuilt packages](docs/releasing/prebuilt-packages.md)
- [Serving](docs/serving.md) · [Service health](docs/operations/service-health.md) · [Startup preflight](docs/operations/startup-preflight.md)
- [Model specifications](docs/model-specification.md) · [Benchmark reproduction](docs/reproduce.md) · [Optimization catalog](docs/optimizations.md)

<a id="related-repositories"></a>

## Related repositories, provenance and license

[USB4 driver](https://github.com/hyukudan/strix-halo-usb4-driver) ·
[Strix Trellis](https://github.com/hyukudan/strix-trellis) ·
[TensorMeld router](https://github.com/hyukudan/tensormeld) ·
[Tierstream expert streaming](https://github.com/hyukudan/tierstream)

<a id="license"></a>

The engine is licensed under [Apache 2.0](LICENSE). The [Linux kernel module](lab/direct_gpu_stream/kernel/)
is GPL-2.0-only. Adopted code keeps its license and notices. Model weights carry their own terms,
including the non-commercial terms by default for MiniMax M3.1-Flash. See
[model provenance](docs/reproduce.md#models-and-provenance) and the [sources ledger](docs/reference/sources-ledger.md).
