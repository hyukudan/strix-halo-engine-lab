# Strix Halo engine lab

[English](README.md) · [Español](README.es.md)

Strix is a native inference engine for AMD Strix Halo (`gfx1151`, ROCm/HIP), on one node or on two nodes linked
by USB4. It also has CUDA routes for NVIDIA RTX, and a Metal backend at reference stage (compile-only, no model
bound yet; see the [support matrix](docs/support-matrix.md)). Every model runs on one shared core: the same
kernels, loaders, KV state, speculation, serving and transport, with the model written as a specification.

The default is the fast path. An option that passes its gate and shows a measured gain is on by default in
the regime where it was measured, so a plain command needs no environment variables. The switches turn things off.

- **Models.** Qwen4-35B-A3B, DeepSeek V4.1 Flash, MiniMax M3.1 Flash, GLM-5.3 Flash, ERNIE 5.5 Flash Preview,
  Inkling 2 Mini, Nemotron 3.5 Bolt E4B (Gemma 4 engine) and Hy4-flash, each with a CLI and an OpenAI-compatible
  HTTP server. Qwen3.8-Flash-Next, Qwen3.8-27B, MiniMax H3 (audio + video) and MiniMax-H3-Image (text to image)
  are also bound. [Model catalog](#models).
- **Specifications.** Models declare their forward pass, tensor roles, state and drafters on the shared core.
  Each generation path binds its model's drafter by default; compatible assets and target verification decide
  whether a request can draft. [Model specifications](docs/model-specification.md) ·
  [Cohort serving](docs/engine/scheduling/multi-request-cohort.md#shared-serving-decoder) ·
  [KV state](docs/architecture/07-state-kv-and-recurrence.md#shared-kv-and-tier-policy).
- **Placement.** Placement uses declared or measured memory and bandwidth. The device catalog includes a Gorgon
  Halo 192 GiB profile with adjustable rank budgets; its bandwidth calibration is pending.
  [Device topology and rank placement](docs/engine/topology.md) · [Two-node inference](docs/engine/serve/two-node.md).
- **Tiers.** EXACT preserves the declared reference bits. FAST is the default production profile and enables the
  gains that pass gate v2. `--profile turbo` adds the qualified TURBO gains.
  [Tiers and gate v2](docs/methodology.md#tiers-and-gate-v2) ·
  [Low-precision operations](docs/architecture/06-quantization-and-numerics.md#shared-low-precision-operations).

## Defaults and how to turn them off

Each profile enables its levers automatically when their runtime guards pass. Nothing has to be switched on.

| To get | Use |
| --- | --- |
| The bitwise reference of the engine | `--profile exact` |
| Every optional item off | `--baseline` or the engine's baseline variable (`STRIX_BASELINE=1` for Qwen) |
| One lever off | Its own switch set to `0`, for example `STRIX_HC_C1_INJECT_NORM=0` ([toggles](docs/toggles.md), [lever inventory](docs/levers/README.md)) |
| Plain decode without a drafter | `--no-mtp` or `STRIX_MTP=0` (same tokens, one at a time) |
| The previous router placement | `strix-router --preset incumbent`, or a single rule off with `--no-work-aware`, `--no-idle-peer-guard`, `--no-slot-cap` |
| The previous pair-prefill cut or transport | `STRIX_QWEN_PF_PIPE_CUT=19`, `--transport usb4gpu` or `--transport tcp` |
| What a command will run, without running it | `--print-effective-config` |

Three things stay opt-in because their gates have not run. They are listed so nobody assumes otherwise.

- rot-lut packs change bits. A 6-bit pack asks for the FAST gate and a pack with any 4-bit entry asks for the
  TURBO gate, so `rot_lut4+6` binds under `--profile turbo`. EXACT never binds a pack.
- Captured-graph decode is `--execution-mode graph`. The default is `eager`.
- The [adaptive depth and SCL options](docs/quality/adaptive-depth.md) default to off and keep each model's
  native depth, including Inkling 2 Mini's trained loop. [Q-gate](docs/quality/q-gate.md) evaluates them.

## Quick start

### Build

One node. You need the ROCm toolchain, the model GGUF and a `prompt.ids` file from the tokenizer.

```bash
git clone https://github.com/hyukudan/strix-halo-engine-lab.git
cd strix-halo-engine-lab
export PATH=/opt/rocm/core-10.1/bin:$PATH
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_HIP_ARCHITECTURES=gfx1151 \
  -DCMAKE_HIP_COMPILER=/opt/rocm/core-10.1/bin/amdclang++ \
  -DSTRIX_ENABLE_HIP_RUNTIME=ON \
  -DSTRIX_ENABLE_EXPERIMENTAL_Q4K_A8_RUNTIME=ON \
  -DSTRIX_BUILD_EXPERIMENTAL_Q4K_A8_PROBE=ON \
  -DSTRIX_USE_OPENSSL_SHA256=ON -DBUILD_TESTING=ON
ninja -C build strix-hip-decode-token strix strix-serve strix-router strix-rot-lut-pack-build
```

### Qwen4-35B-A3B on one node

Build the GGUF and its MTP sidecar from the BF16 release with the [Qwen4 converter](tools/qwen4/convert.py)
(`--mtp-out FILE`). The [pack guide](docs/models/qwen4-35b-a3b.md) lists the packs.

```bash
# CLI: no environment variables
./build/strix-hip-decode-token qwen4-35b-a3b-q4_k.gguf $(cat prompt.ids) --generate 256

# OpenAI-compatible server
./build/strix-serve --model qwen4-35b-a3b --asset qwen4-35b-a3b-q4_k.gguf --port 8080
curl http://localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages": [{"role": "user", "content": "Hello"}], "max_tokens": 128}'
```

- The run prints a JSON receipt with token IDs and timing. `--print-effective-config` prints the resolved
  configuration before any device work.
- With the [MTP sidecar](docs/engine/speculative/mtp-native-cli.md#default-mtp-drafter-bundle) beside the model
  the command decodes with exact MTP speculation. Without it the command decodes the same tokens one at a time.
- The HIP build admits `qwen4-35b-a3b` directly, and the server reports that model id. The CUDA build still
  needs `STRIX_QWEN_DESCRIBED_MODELS=qwen4-35b-a3b`.
- `GET /v1/capabilities` describes what the server executes. A generation field the server does not execute is
  refused with a 400 that names it. [Serving](docs/engine/serving/serving.md).

### DFlash2 block drafter

`--dflash DIR` loads the block drafter declared in the model specification. The target still verifies every
token, so the emitted tokens are those of the same command without the drafter.

```bash
./build/strix-hip-decode-token qwen4-35b-a3b-q4_k.gguf $(cat prompt.ids) --generate 256 --dflash DFLASH_DIR
```

A rot-lut pack of the drafter that sits beside it is found and bound at startup. `--dflash-rot-lut PACK` names
one and `--dflash-rot-lut off` binds none. The shortlist head is on under FAST and TURBO
(`STRIX_DFLASH_SHORTLIST_HEAD=0` restores the full head).
[Block drafter levers](docs/engine/speculative/block-drafter-levers.md).

### rot-lut packs in one command

[rot-lut](docs/formats/rot-lut.md) is the engine's own 4-bit and 6-bit weight format for `gfx1151`.
One command codes a checkpoint: routed experts at 4 bits, dense layers and the head at 6 bits.

```bash
./build/strix-rot-lut-pack-build --weights MODEL.gguf --auto 4+6 --family qwen   --dflash DRAFTER.safetensors            # writes MODEL.rotlut-pack and the drafter pack beside their files
./build/strix-hip-decode-token MODEL.gguf $(cat prompt.ids) --generate 256 --profile turbo   --rot-lut-pack MODEL.rotlut-pack
```

- The pack is bound to the digest of the checkpoint it was coded from. A stale pack is skipped with a named
  record and never stops a startup.
- `STRIX_ROT_LUT_PACK=auto` finds the sibling pack (`<stem>.rotlut-pack` first) under FAST and TURBO for the
  families on the shared family binding (ERNIE, Hy4-flash, Inkling 2 Mini). Qwen takes `--rot-lut-pack`.
- Model quality under gate v2 is pending for every pack, so no pack is a default yet.
  [Pack binding](docs/engine/rot-lut-pack-binding.md) ·
  [one-command build](docs/formats/rot-lut.md#one-command-build---auto).

### Prebuilt accelerator packs (Hugging Face)

Three public repositories under [hyukudan](https://huggingface.co/hyukudan) hold ready-made drafter and rot-lut
files. Each one carries `SHA256SUMS.txt`, an Apache-2.0 license and a card with provenance and limits.

| Repository | Files | State today |
| --- | --- | --- |
| [Qwen4-35B-A3B-MTP-Q8_0](https://huggingface.co/hyukudan/Qwen4-35B-A3B-MTP-Q8_0) | `qwen4-35b-a3b-mtp-1207-q8_0.gguf` (883 MiB) and its relayout receipt | Found automatically in `MTP/` beside the Qwen4 GGUF. Drafts are verified by the target. |
| [Qwen4-35B-A3B-strix-rot-lut46](https://huggingface.co/hyukudan/Qwen4-35B-A3B-strix-rot-lut46) | `qwen4-bound-lut46.rotlut-pack` (16.2 GiB, `rot_lut4+6` target pack) and `qwen4-dflash2-lut4-36.rotlut-pack` (127 MiB, `rot_lut4` DFlash2 drafter pack) | Opt-in, TURBO only. The target pack changes bits and has no gate v2 verdict. |
| [Inkling-2-Mini-strix-rot-lut46](https://huggingface.co/hyukudan/Inkling-2-Mini-strix-rot-lut46) | `inkling2-dflash2-lut4` (193 MiB), `inkling2-mini-dense-head-lut46` (721 MiB) and `inkling2-mini-mtp-lut4` (157 MiB) packs | Format artifacts. No device run with Inkling 2 Mini and no gate v2 verdict. |

**Download and verify.** `hf` comes with `pip install -U huggingface_hub`. Older releases call it
`huggingface-cli download`, with the same arguments.

```bash
hf download hyukudan/Qwen4-35B-A3B-MTP-Q8_0 --local-dir MTP                 # beside the Qwen4 GGUF
hf download hyukudan/Qwen4-35B-A3B-strix-rot-lut46 --local-dir packs/qwen4
hf download hyukudan/Inkling-2-Mini-strix-rot-lut46 --local-dir packs/inkling2
for d in MTP packs/qwen4 packs/inkling2; do (cd "$d" && sha256sum -c SHA256SUMS.txt); done
```

**Qwen4 MTP drafter.** With `MTP/qwen4-35b-a3b-mtp-1207-q8_0.gguf` beside the target, the plain commands decode
with exact MTP speculation. `--no-mtp` gives the same tokens one at a time.

```bash
./build/strix-hip-decode-token qwen4-35b-a3b-q4_k.gguf $(cat prompt.ids) --generate 256
./build/strix-serve --model qwen4-35b-a3b --asset qwen4-35b-a3b-q4_k.gguf --port 8080
```

**Qwen4 rot-lut packs.** These need a build that includes the rot-lut pack binding (`--rot-lut-pack`,
`--dflash-rot-lut`). The target pack is never discovered automatically, so name it.

```bash
# CLI: rot_lut4+6 target pack
./build/strix-hip-decode-token qwen4-35b-a3b-q4_k.gguf $(cat prompt.ids) --generate 256 --profile turbo \
  --rot-lut-pack packs/qwen4/qwen4-bound-lut46.rotlut-pack --rot-lut-source qwen4-35b-a3b-bf16-pleiq4nl.gguf

# CLI: the same, plus the DFlash2 drafter with its rot_lut4 pack
./build/strix-hip-decode-token qwen4-35b-a3b-q4_k.gguf $(cat prompt.ids) --generate 256 --profile turbo \
  --rot-lut-pack packs/qwen4/qwen4-bound-lut46.rotlut-pack --rot-lut-source qwen4-35b-a3b-bf16-pleiq4nl.gguf \
  --dflash DFLASH_DIR --dflash-rot-lut packs/qwen4/qwen4-dflash2-lut4-36.rotlut-pack

# HTTP: the same switches as server-level environment variables
STRIX_ROT_LUT_PACK=packs/qwen4/qwen4-bound-lut46.rotlut-pack \
STRIX_ROT_LUT_SOURCE=qwen4-35b-a3b-bf16-pleiq4nl.gguf \
  ./build/strix-serve --model qwen4-35b-a3b --profile turbo --asset qwen4-35b-a3b-q4_k.gguf --port 8080
```

- **Checkpoint binding.** `qwen4-bound-lut46` was coded from the BF16 GGUF that the
  [Qwen4 converter](tools/qwen4/convert.py) writes (`qwen4-35b-a3b-bf16-pleiq4nl.gguf`, SHA-256
  `d8fe6faf47b55cfc6753675c23b1bd39d46b67dd95459b180b4b2d8a13a54965`). It is served on the Q4_K GGUF through
  `--rot-lut-source`. Neither GGUF is published, so build both and compare the BF16 digest first.
- **A different base GGUF.** A pack never binds to other bytes; the engine names the mismatch. Code your own
  instead: `./build/strix-rot-lut-pack-build --weights YOUR.gguf --auto 4+6 --family qwen`, then pass the
  resulting `YOUR.rotlut-pack` to `--rot-lut-pack`.
- **Drafter pack.** `qwen4-dflash2-lut4-36` is bound to `model.safetensors` of
  [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2). The target verifies
  every drafted token, so this pack cannot change the output ids.
- **What to expect.** The target pack is a different numerical identity from Q4_K. The stored weights stay
  resident beside it, so it adds memory. No speed is claimed here: the campaign on merged `main` will decide.
- **Inkling 2 Mini.** Only `inkling2-dflash2-lut4` has a route that reads it (`--dflash-rot-lut`), and that
  route is not on `main` yet. `inkling2-mini-dense-head-lut46` is all 6-bit, has no head entry and is refused by
  the current Inkling binding, because it holds tensors with no declared stage. No route reads
  `inkling2-mini-mtp-lut4` yet. Each pack can be checked against its source checkpoint:

```bash
./build/strix-rot-lut-pack-build --inspect packs/inkling2/inkling2-dflash2-lut4.rotlut-pack \
  --weights model.safetensors
```

### Two nodes over USB4

**Replicas behind the router.** When the model fits one node, run one server per node and put `strix-router` in
front. The router starts with the `optimal` preset: priced placement, the idle-peer guard, the slot cap and
the workers' published KV credit.

```bash
# on each node
./build/strix-serve --model qwen4-35b-a3b --asset qwen4-35b-a3b-q4_k.gguf --bind 0.0.0.0 --port 8080
# on the node clients talk to
./build/strix-router --listen 0.0.0.0:8090 --replica http://NODE_A:8080 --replica http://NODE_B:8080
```

**Paired prefill.** Two nodes cooperate on one long prompt and decode continues on rank 0. Run the same binary,
model and prompt on both nodes, with `R` set to `0` and `1`.

```bash
STRIX_QWEN_PF_PIPE=1 STRIX_QWEN_PF_PIPE_DECODE=1 \
  ./build/strix-hip-decode-token qwen4-35b-a3b-q4_k.gguf $(cat prompt.ids) --generate 256 --rank "$R"
```

The 40-layer model is cut at layer 20 and the stages talk over `usb4auto`. The USB4 host path sends pipelined
4 MiB chunks under one CRC, and GPU-direct exchanges are weighted by measured cable rate.
[Pair prefill](docs/engine/prefill/pair-prefill.md) · [router](docs/router.md) ·
[transport](docs/engine/transport/communicator.md) · [pair setup](docs/pair-setup.md).

**Pair-only models (DeepSeek).** Two nodes with 128 GB each and two USB4 cables. Run on both nodes, with
`--rank 1` and the other address on the second one:

```bash
scripts/pair/ds41-pair init --rank 0 --peer user@node-b --model-dir /path/to/models
scripts/pair/ds41-pair check && scripts/pair/ds41-pair driver && scripts/pair/ds41-pair build && scripts/pair/ds41-pair fetch
scripts/pair/ds41-pair run --both    # rank 0 only
scripts/pair/ds41-pair smoke         # rank 0 only
```

The script prints root steps and never runs them silently. Details: [pair setup](docs/pair-setup.md).

### Every model

`strix-serve --model NAME` starts the configured server and `strix run --model NAME` generates from the CLI.
FAST is the default profile, so `--profile fast` in the commands below is optional. For the short commands, put
the local asset and launch arguments in `launch/NAME.toml` in your working directory, one file per model on
each node. Paths in the file are relative to the working directory.

```toml
# launch/qwen4-35b-a3b.toml
[serve]
asset = "MODEL.gguf"

[run]
asset = "MODEL.gguf"
args = ["--prompt-ids", "prompt.ids", "--generate", "256"]
```

An optional `backend = "hip"` or `backend = "cuda"` selects a backend. For a pair, put the rank and transport
options in `args` on each node. `--print-effective-config` before `--` prints the selected lever column, weight
formats, KV policy and drafter declaration, then exits.

| Model | Device | Serve | CLI |
|---|---|---|---|
| Qwen3.8 Flash Next | Strix, one node | `strix-serve --model qwen3.8-flash-next --profile fast --asset MODEL.gguf -- --prompt-ids calibration.ids --generate 64` ([calibration prompt](docs/models/qwen3.8/README.md#serving-quick-start)) | `strix run qwen3.8-flash-next --profile fast --asset MODEL.gguf -- --prompt-ids prompt.ids --generate 256` |
| Qwen3.8 Flash Next | Strix pair | Pair CLI | `strix run qwen3.8-flash-next --profile fast --asset MODEL.gguf -- --prompt-ids prompt.ids --generate 256 --deploy deploy.toml --rank R --transport usb4auto` |
| Qwen3.8 Flash Next | RTX, Windows | `strix-serve --model qwen3.8-flash-next --profile fast --backend cuda --asset MODEL.gguf -- --tables TABLES --rope-table rope_cs.bin` | — |
| Qwen3.8-27B | Strix, one node | — | `strix run qwen3.8-27b --profile fast --asset MODEL.gguf -- --prompt-ids @prompt.ids --gen 256` |
| Qwen3.8-27B | Strix pair | — | `strix run qwen3.8-27b --profile fast --asset MODEL.gguf -- --prompt-ids @prompt.ids --gen 256 --tp-rank R --tp-transport usb4auto` |
| Qwen3.8-27B | RTX, Windows | — | `strix run qwen3.8-27b --profile fast --backend cuda --asset MODEL.gguf -- --prompt-ids IDS --n-gen 256` |
| DeepSeek V4.1 Flash | Strix pair | `strix-serve --model deepseek-v4.1-flash --profile fast --asset MODEL.gguf -- --rank R --transport usb4auto` | `strix run deepseek-v4.1-flash --profile fast --asset MODEL.gguf -- --rank R --transport usb4auto` |
| DeepSeek V4.1 Flash | RTX, Windows | Imported-state worker | `strix run deepseek-v4.1-flash --profile fast --backend cuda --asset MODEL.gguf -- --receipt RECEIPT.json --import-state STATE.bin --ref GREEDY.log` |
| MiniMax M3.1 Flash | Strix pair | `strix-serve --model minimax-m3.1-flash --profile fast --asset MODEL_DIR -- --rank R --transport usb4-auto` | `strix run minimax-m3.1-flash --profile fast --asset MODEL_DIR -- R usb4-auto OUTPUT_DIR` |
| GLM-5.3 Flash | Strix pair | `strix-serve --model glm-5.3-flash --profile fast --asset MODEL_DIR -- --world 2 --rank R --transport usb4-auto` | `strix run glm-5.3-flash --profile fast --asset MODEL_DIR -- --world 2 --rank R --transport usb4-auto --prompt PROMPT.u32 --decode 64` |
| Nemotron 3.5 Bolt E4B | Strix, one node | `strix-serve --model nemotron-3.5-bolt-e4b --profile fast --asset MODEL.gguf -- --rope-tables TABLES --tokenizer tokenizer.json` | `strix run nemotron-3.5-bolt-e4b --profile fast --asset MODEL.gguf -- --rope-tables TABLES --ids prompt.ids --max-tokens 256` |
| Hy4 Flash | Strix, one node | Host inspection | `strix run hy4-flash --profile fast --asset PART1.gguf -- PART2.gguf --ids-file prompt.ids --gen 256` |
| Hy4 Flash | Strix pair | Host inspection | `strix run hy4-flash --profile fast --asset PART1.gguf -- PART2.gguf --ids-file prompt.ids --gen 256 --rank R --transport usb4auto` |

Run pair commands on both nodes and substitute `0` and `1` for `R`. The Qwen Flash Next pair command
uses a deployment file declaring a pipeline. Dashes indicate unavailable launcher routes.
Hy4 CLI receipts use BASE as the device reference. Required build targets and sidecar assets
are listed in the engine guides. [Getting started](docs/getting-started/README.md)

KV precision follows the tier. Qwen3.8-27B HIP decode CLIs select Int8G16 KV in FAST. HIP TURBO selects
Int4G16 and can be overridden with `--kv int8` or `--kv bf16`. Dense Qwen CUDA selects E4M3 KV in admitted
TURBO regimes. DeepSeek keeps its model-defined KV in every tier.
[KV defaults and qualification](docs/architecture/07-state-kv-and-recurrence.md#shared-kv-and-tier-policy).

## What Wave 5E added to the shared core

Each item lives in the shared code, so every model that binds the family gets it.

| Area | What it is | State |
| --- | --- | --- |
| rot-lut4 / rot-lut6 | Rotated rows, a per-matrix level table and quarter-octave scales, at 4 or 6 bits per weight. Fused routed-MoE kernels use 67–71 and 53–58 vector registers and reach the device's full 16-wave occupancy with no scratch and no spills. The pack's page cache is released after upload. | Kernels match the host reference bitwise. Binding is opt-in; gate v2 pending. [Format](docs/formats/rot-lut.md) |
| DFlash2 | Block drafter on the target's tapped rows, with a rot-lut4 drafter pack, a shortlist head over 98,304 static ids plus control ids, and a width planner that picks the verify width from observed round time and acceptance. | Target verification is exact. The planner's cut is opt-in (`STRIX_MTP_BURST_DEPTH=1`). [Contract](docs/engine/speculative/burst-depth-and-block-drafter-contract.md) |
| MTP and DSpark | Exact self-speculation from a sidecar, bound by default on every generation path that has the assets. | Default. [Speculative decoding](docs/architecture/09-speculative-decoding.md) |
| USB4 transport | Pipelined 4 MiB host chunks under a single CRC, fastest cable first, GPU-direct exchanges weighted by cable rate, automatic pairing. | Default, each with its own off switch. [Communicator](docs/engine/transport/communicator.md) |
| `strix-router` | One engine per node behind one address. The `optimal` preset places by priced work and published KV credit. Inline images enter the routing key as a digest. | Default preset. [Router](docs/router.md) |
| Vision tower | One `vision::Encoder` for every family; a model supplies only an adapter. Host preprocessing is threaded and device buffers come from a shared scratch pool. | Served on the DeepSeek pair. Other bindings await their device run. [Image input](docs/engine/vision.md) |
| Sibling pack discovery | One rule finds `<stem>.rotlut-pack` beside a checkpoint, a checkpoint directory or an index file, and checks the digest once. | On request (`STRIX_ROT_LUT_PACK=auto`). [Family bindings](docs/engine/family-multipliers.md) |

<a id="models"></a>

## Model catalog

The eight flagship models, with what each route does today. "Bound" means the code path exists and passes its
host tests; it becomes "qualified" after its device run and gate.

| Model | Topology | CLI | HTTP | Drafter | Image input | rot-lut binding |
| --- | --- | --- | --- | --- | --- | --- |
| [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md) | 1 node, replicas behind the router, or paired prefill | Yes | Yes | MTP by default; DFlash2 with `--dflash` | Bound (`--vision FILE`); device run pending | Routed experts, dense and head |
| [DeepSeek V4.1 Flash](docs/models/deepseek-v4.1/README.md) | USB4 pair; RTX standalone | Yes | Yes | DSpark | Served on the pair (`--vision`) | Head (hybrid overlay) |
| [MiniMax M3.1 Flash](docs/models/minimax-m3.1/README.md) | USB4 pair, TP2 | Yes | Yes, eight contexts | DSpark | No | Not bound |
| [GLM-5.3 Flash](docs/models/glm-5.3/README.md) | USB4 pair, TP2 | Yes | Yes, cohort | MTP | Bound on the cohort (`--vision`); tower on the host | Hybrid overlay |
| [ERNIE 5.5 Flash Preview](docs/models/ernie-5.5-flash-preview/device-pair.md) | USB4 pair | Yes | Yes | Automatic when admitted | No | Head |
| [Inkling 2 Mini](docs/models/inkling2-mini/README.md) | 1 node (HIP or CUDA), or replicas | Yes | Yes | Auto (MTP, DFlash2) | Bound on CLI and HTTP with one adapter; device run pending | Head and DFlash2 drafter |
| [Nemotron 3.5 Bolt E4B](docs/models/nemotron-3.5-bolt-e4b/README.md) (Gemma 4 engine) | 1 node; opt-in pair prefill | Yes | Yes | MTP | No | Head and dense projections |
| [Hy4-flash](docs/models/hy4-flash/README.md) | 1 node or USB4 pair | Yes | Yes on one node; the tensor pair serves one slot | Drafter | No | Head |

With matching request inputs, model, backend, tier and lever values, the CLI and the server resolve through the
same code and must produce the same output. Qwen3.8-27B and Hy4-flash can split pair prefill by layer while
keeping tensor-parallel decode
([pair prefill](docs/engine/prefill/pair-prefill.md#layer-split-prefill-before-tensor-parallel-decode)).

### Weights, memory and profiles

`fast` selects qualified options for the regime. `quality` uses a higher-precision pack where one exists.

| Model | Single / pair | Profiles | Memory | Weights |
|---|---|---|---|---|
| Qwen4-35B-A3B (Q4_K GGUF and other packs) | single, two replicas behind the router, or paired prefill | FAST model preset, EXACT reference, TURBO packs | fits whole on one 128 GiB node | built locally with the [Qwen4 converter](tools/qwen4/convert.py); [pack guide](docs/models/qwen4-35b-a3b.md) |
| Qwen3.8-Flash-Next (UD-Q4_K_XL) | single, two replicas behind a router or opt-in pair prefill | MTP with drafter bundle; automatic prefill; `fast` | 111 GB weights on a 128 GB node | [UD-Q4_K_XL GGUF](https://huggingface.co/hyukudan/Qwen3.8-Flash-Next-GGUF-mirror) (mirror of `unsloth`, read as published); [distilled Q8_0 MTP draft head](https://huggingface.co/hyukudan/Qwen3.8-Flash-Next-MTP-distillG-Q8_0) |
| Qwen3.8-27B (IU4 GGUF) | single or TP pair, opt-in HIP build | FAST model preset, EXACT reference, route-specific TURBO | 128 GB per node | [GGUF contract](docs/models/qwen3.8-27b/README.md) |
| Hy4-flash (Q4_K_M GGUF) | single or USB4 pair, experimental HIP build | FAST default; BASE reference | 128 GB per node | [two-part GGUF](docs/models/hy4-flash/README.md#pack) |
| DeepSeek V4.1 Flash (2-bit experts, 6.5-bit trellis dense) | pair over USB4 | FAST model preset, EXACT reference | 2 x 128 GB | [expert GGUF](https://huggingface.co/hyukudan/deepseek-v4.1-flash-gguf-mirror), [dense overlay](https://huggingface.co/hyukudan/DeepSeek-V4.1-Flash-1017-strix-dense-U6), [trellis packs](https://huggingface.co/hyukudan/DeepSeek-V4.1-Flash-1017-strix-trellis-EXL3) |
| MiniMax M3.1 Flash (EXL3 3.06 bpw) | pair TP2 | FAST model preset, EXACT reference | 2 x 128 GB | [EXL3 3.06 bpw](https://huggingface.co/hyukudan/MiniMax-M3.1-Flash-EXL3-EAQ-v1-3.06-bpw-mirror) (mirror of `Mia-AiLab`, with our EXL3 draft); [draft source](https://huggingface.co/hyukudan/MiniMax-M3.1-Flash-DFlash2-mirror) |
| GLM-5.3 Flash (EXL3 4.05 bpw) | pair TP2 | FAST model preset, EXACT reference, TURBO with admitted WMMA prefill | 2 x 128 GB | [EXL3 4.05 bpw](https://huggingface.co/hyukudan/GLM-5.3-Flash-exl3-mirror) (mirror of `turboderp`) |
| Inkling 2 Mini | single HIP or CUDA, or served replicas | EXACT model preset, FAST and TURBO by regime | Budget at load | [Checkpoint and route details](docs/models/inkling2-mini/README.md) |
| ERNIE 5.5 Flash Preview | HIP pair | EXACT model preset, automatic admitted drafting | Budget per rank | [Pair and assets](docs/models/ernie-5.5-flash-preview/device-pair.md) |
| Nemotron 3.5 Bolt E4B (Q4_K_M; EXL3 for `quality`) | single, opt-in build; opt-in pair prefill (`STRIX_G4_PAIR=1`) | exact default; `fast`; `quality` | 128 GB per node | official Q4_K_M GGUF (not mirrored by us); [EXL3 pack](https://huggingface.co/hyukudan/Nemotron-3.5-Bolt-E4B-EXL3); [MTP drafter](https://huggingface.co/hyukudan/Nemotron-3.5-Bolt-E4B-MTP-Drafter) |
| MiniMax H3 (audio + video) | single or pair, opt-in build | dense reference; FAST levers each with its own flag | 128 GB per node | not published by us; upstream [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/54472221d27c695fca9621b0c3ed52f06c4af707) ([files](docs/models/minimax-h3/README.md#install-and-run)) |
| MiniMax-H3-Image (int8 or W4A8) | single or pair (`strix-h3-image`), opt-in build | GPU VAE; `--parallel sequence` for one image, `request` for several | 128 GB per node | not published by us; upstream [Comfy-Org/MiniMax-H3-Image](https://huggingface.co/Comfy-Org/MiniMax-H3-Image/tree/0bb149f51e3156ed4b90dd45d5620346bfe1df8f) |

Our weights on Hugging Face: [huggingface.co/hyukudan](https://huggingface.co/hyukudan). Mirrors keep the upstream files; revisions, file names and licenses: [models and provenance](docs/reproduce.md#models-and-provenance).

<a id="discrete-gpu"></a>

Optional RTX PRO 6000 (96 GB) routes: DeepSeek standalone, DeepSeek RTX + pair, Qwen prefill offload, Qwen serve and
GLM on one card (draft). See [using a discrete GPU](docs/discrete-gpu.md).

Every switch, its default and when other hardware wants a different value: [toggles](docs/toggles.md).
Optional quality levers (off by default, EXACT unchanged): [adaptive depth and selective lookahead](docs/quality/adaptive-depth.md).

## Results

The Strix Halo measurements use Ryzen AI Max+ 395 nodes with Radeon 8060S graphics, 128 GB per node and
factory power limits. A pair uses two nodes linked by USB4. Each table identifies its measured build. See
the [methodology](docs/methodology.md) and [performance ledger](docs/records/best_on_record.md).

### Wave 5E receipts (Qwen4-35B-A3B, before merge)

These rows were measured on the Wave 5E integration tree, before it merged, on one or two Strix Halo nodes.
The power state, the running kernel and `amdgpu.iommu_perfopt` were not recorded with them. The final campaign
on `main` replaces every row; until then they describe that tree only.

| What | Hardware | Baseline | Wave 5E | Change | Check |
| --- | --- | ---: | ---: | ---: | --- |
| Paired prefill, 32,768-token prompt, cut 20 over `usb4auto` | USB4 pair | — | 6.339 s (5,169 tok/s) | — | Tokens identical to one node |
| Paired prefill, 131,072-token prompt, cut 20 over `usb4auto` | USB4 pair | — | 25.376 s (5,165 tok/s) | — | Tokens identical to one node |
| Pair handoff, 32K prompt | USB4 pair | 0.2186 s | 0.2049 s | −6.3 % | 0 transport errors, tokens identical |
| Pair handoff, 128K prompt | USB4 pair | 0.7386 s | 0.7256 s | −1.8 % | 0 transport errors, tokens identical |
| Router, 16 concurrent mixed requests, `optimal` against `incumbent`, interleaved | 2 replicas | 129.8 tok/s | 140.6 tok/s (peak 157.6) | +8.3 % | 0 errors; placement 9/9 against 10/8 |
| Router, TTFT p50, same run | 2 replicas | 8.07 s | 6.64 s | −17.7 % (cold start −45.8 %) | — |
| C1 decode, HC inject-norm fold, interleaved | 1 node | 48.07 tok/s | 48.43 tok/s | +0.7 % | 128/128 tokens equal |
| Prefill, fused MoE inject (PF-2) | 1 node | 10,049 ms | 9,971 ms | −0.8 % | Tokens identical |
| Routed MoE step, 16 rows, `rot_lut4+6` against `Q4_K_A8` | 1 node | 60.95 ms | 56.12 ms | −7.9 % | Step timing only; no model gate |
| Routed MoE step, 32 rows, `rot_lut4+6` against `Q4_K_A8` | 1 node | 117.33 ms | 103.58 ms | −11.7 % | Step timing only; no model gate |
| DFlash2 draft, one round, rot-lut4 drafter with the shortlist head | 1 node | 8.6 ms | 3.9 ms | −55 % | 256/256 tokens equal to the run without the drafter |

One-node prefill on an earlier Wave 5E build, for scale: 32K in 10.05 s (3,261 tok/s), 64K in 21.43 s
(3,058 tok/s), 128K in 45.57 s (2,876 tok/s). The pair-to-one-node ratio is taken in the final campaign, on one
build.

Two limits of these receipts. The rot-lut rows time a kernel step, not a served model: `rot_lut4+6` changes
bits and its gate v2 verdict is pending. Served C8 with a bound pack still showed 7.9–11.2 s of device memory
evictions in that tree, and the fix for them is unmeasured.

### Final campaign (2026-12-11)

Strix Halo nodes (`gfx1151`, 128 GiB UMA each; pairs over two USB4 Gen3 cables), kernel `7.4.0-070400rc1-generic`,
factory power limits, `0 ms` of KFD evictions on the verified runs. The base tree is `83c6d0859b` (Wave 5E on
`main`); later rows name the pull request that carries the measured change. Every pull request named below is
merged on `main`.

#### Qwen4-35B-A3B

One node unless marked. C1 decode, greedy, default drafter.

| Measurement | Code | JSON | Prose |
| --- | ---: | ---: | ---: |
| C1 decode, MTP with no flags, `Q4_K` (tok/s) | 154.2 | 160.9 | 72.6 |
| C1 decode, DFlash2 with the `rot_lut4+6` target pack (16.2 GiB), TURBO (tok/s) | 154.4 *(B8)* | 161.6 *(B8)* | 90.4 *(with #1455)* |
| C8 served, `Q4_K_A8` (tok/s) | 237.2 *(C1 Edit 260.4)* | 238.5 | 189.1 |
| C8 served, `rot_lut4+6` under TURBO (tok/s) | 233.4 *(C1 Edit 273.2)* | 227.0 | 190.4 |

| Measurement | Value |
| --- | ---: |
| Prefill, one node, 32K / 64K / 128K (tok/s) | 3,324 / 3,034 / 2,824 *(TURBO on `83c6d0859b`; with the Wave 5F MTP prefill, #1455: 3,315 / 3,134 / 2,917; FAST 2,539 / 2,408 at 32K / 64K)* |
| Prefill, USB4 pair, 32K / 64K / 128K (tok/s) | 5,150 / 5,279 / 5,137 *(TURBO on `83c6d0859b`; best Wave 5E receipts 5,169 at 32K and 5,165 at 128K)* |
| Prefill, pair-to-one-node ratio on `83c6d0859b`, 32K / 64K / 128K | 1.55× / 1.74× / 1.82× |
| C8 served with `rot_lut4+6`, device memory eviction time (s) | 0.00 *(17.35 GiB of page cache released)* |
| `rot_lut4+6` gate v2 verdict under TURBO | pending *(256/256 greedy parity; 0-byte row probe PASS)* |
| Routed MoE step, 16 / 32 rows, `rot_lut4+6` against `Q4_K_A8` (ms) | 56.12 / 103.58 against 60.95 / 117.33 *(microbench; 0 differing bytes)* |
| Router, two replicas, C16: aggregate / TTFT p50 / TTFT p90 | 62.5 chunks/s / 0.006 s / 7.46 ms *(p90 −14.8 % against `incumbent`; 32/32 ok)* |
| Vision tower on the GPU, one image encode (ms) | 0.54–1.51 *(shared HIP tower, cos = 1.000000; Inkling HTTP image end to end 1,027 ms)* |

#### Levers made default since Wave 5F

Each lever has its own off switch (`=0`) and is off under `--baseline`. EXACT rows keep every bit (same token
ids and logits as the switch off); FAST rows passed `gate_v2.py` against the exact path of the same engine.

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

#### Other flagship models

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

Earlier rows of the same campaign, FAST with default settings.

| Model | Hardware | C1 decode (tok/s) | C8 served (tok/s) | Prefill 32K (tok/s) |
| --- | --- | ---: | ---: | ---: |
| DeepSeek V4.1 Flash | USB4 pair | 77.7 *(Edit)* / 36.9 *(Prose)* | 139.8 *(Edit)* / 146.1 *(Prose)* | 1,269.1 *(warm, 32.5K, before #1462)* |
| MiniMax M3.1 Flash | USB4 pair | 26.2 *(Edit)* / 20.1 *(Prose)* | 98.8 *(Prose)* / 71.8 *(Edit)* | 680.5 *(32.5K)* |
| GLM-5.3 Flash | USB4 pair | 36.2 *(Prose)* | 72.9 *(Prose e2e)* | 580.6 *(32.5K; 8K: 616)* |
| ERNIE 5.5 Flash Preview | USB4 pair | 17.98 *(no flags, with #1456)* | 16.46 *(no flags e2e, 8 slots)* | 120.1 *(rank 0 exact, 32.5K)* |
| Hy4-flash | 1 node | 23.2 | 46.6 *(e2e, +20 % against exact)* | 688.7 *(32.5K)* |
| Nemotron 3.5 Bolt E4B (Gemma 4 engine) | 1 node | 205.6 *(2K MTP)* / 73.9 *(8K)* | 250.1 *(`--streams 8`)* | 4,345.1 *(32.5K; 2K: 4,906.9)* |
| Inkling 2 Mini | 1 node | 51.7 | 240.1 *(FAST)* / 316.5 *(TURBO)* | 1,889.2 *(35K)* |

### Merged-main results, 2026-11-30

The tables below are the last receipts taken on merged `main`. They predate Wave 5E and the Qwen4 binding.

### Strix Halo (HIP)

#### Single-request HTTP decode

Measured on `697e0a9296`, 2026-11-30. FAST with default settings. One HTTP request (C1), up to 256 greedy
output tokens, after warm-up. Decode rates exclude time to first token (TTFT). Each triplet follows the
listed prompt lengths.

| Model | Hardware | Content | Drafting | Prompt (tokens) | Default (tok/s) | Plain (tok/s) |
| --- | --- | --- | --- | --- | ---: | ---: |
| [DeepSeek V4.1 Flash](docs/models/deepseek-v4.1/README.md) | USB4 pair | Code | DSpark | 1,796 / 6,348 / 21,249 | 60.2 / 54.4 / 59.1 | 24.6 / 24.6 / 24.6 |
| [DeepSeek V4.1 Flash](docs/models/deepseek-v4.1/README.md) | USB4 pair | Prose | DSpark | 1,745 / 6,260 / 24,151 | 50.7 / 52.6 / 54.2 | 24.7 / 24.4 / 24.5 |
| [DeepSeek V4.1 Flash](docs/models/deepseek-v4.1/README.md) | USB4 pair | Chat | DSpark | 1,716 / 6,601 / 24,778 | 31.8 / 31.7† / 35.4 | 24.7 / 24.7† / 24.7 |
| [GLM-5.3 Flash](docs/models/glm-5.3/README.md) | USB4 pair | Code | MTP | 1,695 / 6,062 / 19,829 | 42.6 / 38.5 / 39.3 | 25.9 / 25.5 / 25.2 |
| [GLM-5.3 Flash](docs/models/glm-5.3/README.md) | USB4 pair | Prose | MTP | 1,813 / 6,377 / 24,390 | 45.7 / 41.2 / 42.9 | 25.8 / 25.5 / 25.1 |
| [GLM-5.3 Flash](docs/models/glm-5.3/README.md) | USB4 pair | Chat | MTP | 1,781 / 6,717 / 25,017 | 39.5 / 36.5 / 32.8 | 25.9 / 25.5 / 25.2 |
| [MiniMax M3.1 Flash](docs/models/minimax-m3.1/README.md) | USB4 pair | Code | DSpark | 1,879 / 6,281 / 20,385 | 28.1 / 29.3 / 24.1 | 26.9 / 29.0 / — |
| [MiniMax M3.1 Flash](docs/models/minimax-m3.1/README.md) | USB4 pair | Prose | DSpark | 1,877 / 6,294 / 23,731 | 39.0 / 27.2 / 26.1 | 28.0 / 27.2 / — |
| [MiniMax M3.1 Flash](docs/models/minimax-m3.1/README.md) | USB4 pair | Chat | DSpark | 1,852 / 6,635 / 24,360 | 27.7 / 23.2 / 22.3 | 25.6 / 23.3 / — |
| [Qwen3.8-Flash-Next](docs/models/qwen3.8/README.md) | 1 node | Code | MTP | 1,879 / 6,486 / 21,153 | 34.8 / 55.8 / 45.9 | — / — / — |
| [Qwen3.8-Flash-Next](docs/models/qwen3.8/README.md) | 1 node | Prose | MTP | 1,951 / 6,631 / 25,155 | 42.2 / 51.6 / 39.6 | — / — / — |
| [Qwen3.8-Flash-Next](docs/models/qwen3.8/README.md) | 1 node | Chat | MTP | 1,921 / 7,000 / 25,835 | 37.8 / 37.0 / 37.3 | — / — / — |
| [Inkling 2 Mini](docs/models/inkling2-mini/README.md) | 1 node | Code | Auto | 2,074 / 7,974 / 27,121 | 38.5 / 39.7 / 37.0 | 36.9 / 35.5 / 32.2 |
| [Inkling 2 Mini](docs/models/inkling2-mini/README.md) | 1 node | Prose | Auto | 2,030 / 7,180 / 27,498 | 43.1 / 42.8 / 40.5 | 36.9 / 35.6 / 32.1 |
| [Inkling 2 Mini](docs/models/inkling2-mini/README.md) | 1 node | Chat | Auto | 1,990 / 7,575 / 28,229 | 35.9 / 34.4 / 34.0 | 36.9 / 35.6 / 32.0 |
| [Nemotron 3.5 Bolt E4B](docs/models/nemotron-3.5-bolt-e4b/README.md) | 1 node | Code | MTP | 1,998 / 7,036 / 23,454 | — / — / 65.4 | — / — / 35.5 |
| [Nemotron 3.5 Bolt E4B](docs/models/nemotron-3.5-bolt-e4b/README.md) | 1 node | Prose | MTP | 1,872 / 6,534 / 24,856 | 132.4 / 119.3 / 99.9 | 72.7 / 65.0 / 63.2 |
| [Nemotron 3.5 Bolt E4B](docs/models/nemotron-3.5-bolt-e4b/README.md) | 1 node | Chat | MTP | 1,849 / 6,902 / 25,535 | 71.9† / 63.4 / 44.2† | 48.9† / 42.2 / 30.9† |

† DeepSeek chat at 6,601 prompt tokens emitted 245 tokens. Nemotron chat at 1,849 / 25,535 prompt tokens
emitted 228 / 245 tokens. The code prompts at 1,998 / 7,036 tokens ended after 120 / 12 output tokens.
The plain arm used `--draft off`.

#### CLI decode

Measured on `697e0a9296`, 2026-11-30. CLI in FAST with default settings, one request and up to 256 output
tokens. Hy4 uses BASE as its reference. Prose prompts.

| Model | Hardware | Drafting | Prompt (tokens) | Default (tok/s) | Plain (tok/s) |
| --- | --- | --- | --- | ---: | ---: |
| [Qwen3.8-Flash-Next](docs/models/qwen3.8/README.md) | 1 node | MTP | 2,048 / 8,192 / 32,500 | 40.6 / 48.0 / — | 23.3 / 23.8 / 23.6 |
| [Qwen3.8-27B](docs/models/qwen3.8-27b/README.md) | 1 node | MTP | 2,048 / 8,192 / 32,500 | 51.2 / 39.0 / 39.0 | 14.2 / 13.9 / 13.1 |
| [Hy4-flash](docs/models/hy4-flash/README.md) | 1 node | Drafter | 2,048 / 8,192 / 32,500 | 24.9 / 25.3 / 26.8 | 17.0 / 17.0 / 16.9 |

Measured on `42fd3c3f7e`, 2026-11-30. CLI in FAST with default settings, one request and up to 128 output
tokens. Hy4 uses BASE as its reference.

| Model | Hardware | Drafting | Prompt (tokens) | Default (tok/s) | Plain (tok/s) |
| --- | --- | --- | --- | ---: | ---: |
| [Qwen3.8-27B](docs/models/qwen3.8-27b/README.md) | 1 node | MTP | 2,048 / 8,192 | 36.6 / 38.0 | 14.2 / 13.9 |
| [Qwen3.8-27B](docs/models/qwen3.8-27b/README.md) | USB4 pair | MTP | 2,048 / 8,192 | 43.8 / 42.1 | — |
| [Hy4-flash](docs/models/hy4-flash/README.md) | 1 node | Drafter | 2,048 / 8,192 | 23.9 / 24.1 | 17.0 / 17.0 |
| [Hy4-flash](docs/models/hy4-flash/README.md) | USB4 pair | Drafter | 2,048 / 8,192 | 31.1 / 28.6 | — |
| [GLM-5.3 Flash](docs/models/glm-5.3/README.md) | USB4 pair | MTP | 2,048 / 8,192 | 40.0 / 34.6 | — |
| [MiniMax M3.1 Flash](docs/models/minimax-m3.1/README.md) | USB4 pair | DSpark | 2,048 / 8,192 | 52.0 / 44.4 | — |

Pair-to-one-node scaling with default drafting, in prompt order. Qwen3.8-27B 1.20× / 1.11×. Hy4-flash 1.30× / 1.19×.

#### Strix Halo prefill

Measured on `42fd3c3f7e`, 2026-11-30. FAST with default settings except where marked TURBO. Measured
pairs used host-only USB4 transport with the 2bq layout. CLI rows at 32,500 tokens come from one run.
HTTP runs discarded warm-up.

| Model | Hardware | Route | Profile | Prompt (tokens) | Prefill (tok/s) |
| --- | --- | --- | --- | --- | ---: |
| [Qwen3.8-Flash-Next](docs/models/qwen3.8/README.md) | 1 node | CLI | FAST | 2,048 / 8,192 / 32,500 | 322.5 / 1,202.2 (varies) · 1,895.5 / 1,897.1 · 1,566.6 |
| [Qwen3.8-27B](docs/models/qwen3.8-27b/README.md) | 1 node | CLI | FAST | 2,048 / 8,192 / 32,500 | 707.2 / 646.5 / 557.7 |
| [Qwen3.8-27B](docs/models/qwen3.8-27b/README.md) | USB4 pair | CLI (TP2) | FAST | 2,048 / 8,192 / 32,500 | 908.0 / 1,057.4 / 968.5 |
| [Hy4-flash](docs/models/hy4-flash/README.md) | 1 node | CLI | FAST | 2,048 / 8,192 / 32,500 | 822.3 / 782.3 / 735.5 |
| [Hy4-flash](docs/models/hy4-flash/README.md) | USB4 pair | CLI (layers) | FAST | 2,048 / 8,192 / 32,500 | 818.0 / 1,354.1 / 1,326.3 |
| [DeepSeek V4.1 Flash](docs/models/deepseek-v4.1/README.md) | USB4 pair | CLI (TP2) | FAST | 2,048 / 8,192 / 32,500 | 785.7 / 1,681.7 / 1,522.3 |
| [GLM-5.3 Flash](docs/models/glm-5.3/README.md) | USB4 pair | CLI (TP2) | FAST | 2,048 / 8,192 / 32,500 | 721.1 / 913.3 / 634.0 |
| [MiniMax M3.1 Flash](docs/models/minimax-m3.1/README.md) | USB4 pair | CLI (TP2) | FAST | 2,048 / 8,192 / 32,500 | 319.0 / 720.1 / 720.7 |
| [ERNIE 5.5 Flash Preview](docs/models/ernie-5.5-flash-preview/device-pair.md) | USB4 pair | CLI (layers) | FAST | 2,048 / 8,192 / 32,500 | 368.4 / 566.4 / 594.8 |
| [Nemotron 3.5 Bolt E4B](docs/models/nemotron-3.5-bolt-e4b/README.md) | 1 node | CLI | FAST | 2,048 / 8,192 / 32,500 | 3,969.6 / 3,888.9 / 3,487.1 |
| [Gemma 4 path](docs/models/nemotron-3.5-bolt-e4b/README.md) | 1 node | CLI | FAST | 2,048 / 8,192 | 5,068.3 / 4,950.7 |
| [Inkling 2 Mini](docs/models/inkling2-mini/README.md) | 1 node | HTTP | FAST | 2,280 / 9,116 / 35,170 | 1,859.6 / 2,251.9 / 1,920.9 |
| [Inkling 2 Mini](docs/models/inkling2-mini/README.md) | 1 node | HTTP | TURBO | 2,280 / 9,116 / 35,170 | 2,131.9 / 2,441.8 / 2,076.9 |
| [Qwen3.8-Flash-Next](docs/models/qwen3.8/README.md) | 1 node | HTTP | FAST | 2,136 | 929.0 |
| [DeepSeek V4.1 Flash](docs/models/deepseek-v4.1/README.md) | USB4 pair | HTTP | FAST | 1,971 | 695.7 |
| [GLM-5.3 Flash](docs/models/glm-5.3/README.md) | USB4 pair | HTTP | FAST | 2,037 | 698.0 |
| [MiniMax M3.1 Flash](docs/models/minimax-m3.1/README.md) | USB4 pair | HTTP | FAST | 1,923 | 307.1 |
| [Nemotron 3.5 Bolt E4B](docs/models/nemotron-3.5-bolt-e4b/README.md) | 1 node | HTTP | FAST | 2,118 | 3,634.9 |

Pair-to-one-node scaling in table prompt order. Qwen3.8-27B 1.28× / 1.64× / 1.74×. Hy4-flash 0.99× / 1.73× / 1.80×.

ERNIE used synthetic repeated-token prompts.

The Qwen Flash CLI row lists repeat values within each prompt length. At 2,048 tokens the rate varied
with page-cache residency. Pair prefill requires a measurement on the admitted deployment.

#### Additional HIP results

Measured 2026-11-30 on HIP with the Strix Halo hardware and factory power limits above.
[Workloads and validation details](docs/performance.md#hip-results-from-2026-11-30).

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
| [Qwen3.8-Flash-Next](docs/models/qwen3.8/README.md) | 1 node | `--http-batch 8` | 31.8 | 45.7 | 62.1 | 75.7 | 59.9 |
| [Inkling 2 Mini](docs/models/inkling2-mini/README.md) | 1 node | Auto slots, 8,192 context | 29.4 | 31.5 | 38.0 | 44.3 | 50.6 |
| [Nemotron 3.5 Bolt E4B](docs/models/nemotron-3.5-bolt-e4b/README.md) | 1 node | Cohort route | 130.3 | 122.9 | 186.7 | 214.9 | 219.3 |
| [DeepSeek V4.1 Flash](docs/models/deepseek-v4.1/README.md) | USB4 pair | 8 slots, 8,192 context | 37.5 | 44.7 | 48.9 | 67.0 | 67.4 |
| [GLM-5.3 Flash](docs/models/glm-5.3/README.md) | USB4 pair | Cohort route | 27.9 | 33.3 | 36.8 | 40.5 | 40.5 |
| [MiniMax M3.1 Flash](docs/models/minimax-m3.1/README.md) | USB4 pair | 8 slots | 20.4 | 29.4 | 41.8 | 57.6 | 58.3 |
| [ERNIE 5.5 Flash Preview](docs/models/ernie-5.5-flash-preview/device-pair.md) | USB4 pair | 1 slot, serialized | — | — | — | 16.7 | — |

### RTX PRO 6000 (CUDA)

#### Single-request HTTP decode

Measured on `697e0a9296`, 2026-11-30. RTX PRO 6000, 522 W power limit. FAST with default settings, HTTP
C1, one slot, 34,816-token context limit, and 256 greedy tokens per request after warm-up. Decode
excludes TTFT. Inkling used the executable built at `4598ff4edc`, with the same CUDA source
as `697e0a9296`. Qwen Flash used the GSQ-RCO-IQ3_S weight pack.

| Model | Content | Drafting | Prompt (tokens) | Default (tok/s) | Plain (tok/s) |
| --- | --- | --- | --- | ---: | ---: |
| [Inkling 2 Mini](docs/models/inkling2-mini/README.md) | Code | Auto | 2,074 / 7,974 / 27,121 | 87.6 / 88.7 / 61.0 | 88.4 / 78.3 / 56.9 |
| [Inkling 2 Mini](docs/models/inkling2-mini/README.md) | Prose | Auto | 2,030 / 7,180 / 27,498 | 96.4 / 85.2 / 60.1 | 88.5 / 79.4 / 56.6 |
| [Inkling 2 Mini](docs/models/inkling2-mini/README.md) | Chat | Auto | 1,990 / 7,575 / 28,229 | 90.7 / 80.7 / 58.9 | 88.6 / 78.8 / 55.8 |
| [Qwen3.8-Flash-Next](docs/models/qwen3.8/README.md) | Code | MTP | 1,879 / 6,486 / 21,153 | 134.1 / 127.9 / 130.2 | 90.9 / 93.5 / 94.7 |
| [Qwen3.8-Flash-Next](docs/models/qwen3.8/README.md) | Prose | MTP | 1,951 / 6,631 / 25,155 | 147.4 / 155.1 / 142.9 | 99.4 / 104.0 / 85.4 |
| [Qwen3.8-Flash-Next](docs/models/qwen3.8/README.md) | Chat | MTP | 1,921 / 7,000 / 25,835 | 138.9 / 128.7 / 121.4 | 92.0 / 88.3 / 80.3 |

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

<details>
<summary>Historical Strix Halo tier measurements</summary>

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
FAST identities it applies). See [methodology](docs/methodology.md) for measurement conditions.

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

For route-specific qualification, see [cohort serving](docs/engine/scheduling/multi-request-cohort.md#shared-serving-decoder) and [KV precision](docs/architecture/07-state-kv-and-recurrence.md#shared-kv-and-tier-policy).

<a id="hardware"></a>

## Different hardware

The deployment planner budgets measured device memory for the requested KV context,
workspace and supported weight formats/topologies before loading. See
[deployment on different hardware](docs/deployment.md) for inspection, TOML examples,
orchestrator APIs and current integration limits, including pending INT4 runtimes.

## Image input

One shared vision runtime serves every family, and a model supplies only an adapter. DeepSeek V4.1 on the
two-node pair is the route that has run on the device. It accepts images in OpenAI-style chat completions: add
an `image_url` part to a user message. It is off by default. Start the server with `--vision <vision GGUF>` on
rank 0, together with `--prefill-path device`.

```bash
curl http://localhost:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": [
    {"type": "text", "text": "Describe this image."},
    {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}]}]}'
```

Limits: PNG and JPEG only; images over the row budget, video, and image requests with `session_id` are refused.
`strix-serve --vision FILE` passes the tower to the Qwen4, GLM-5.3 and Inkling 2 Mini servers. Those bindings
pass their host tests and still need their device run, so treat them as drafts. MiniMax, ERNIE, Nemotron and
Hy4-flash do not take images. Details: [image input](docs/engine/vision.md) ·
[adapters](docs/engine/vision-adapters.md).

## How it works

- One shared kernel core: GGUF and EXL3 readers, quantized matrix kernels, attention, the memory planner and the
  receipts. The core knows no model.
- Each model family is a module with its own contract, layer walk, plan and gates
  ([model families](docs/models/model-families.md)).
- The engine picks kernels by the number of rows in flight. One-row decode reads the smallest weights.
  Wide verify and prefill use the matrix-core and integer paths ([regime rule](docs/toggles.md#the-regime-rule)).
- Verified speculation includes a per-regime drafter selector on eligible routes. See the [drafter selector](docs/architecture/09-speculative-decoding.md#per-regime-drafter-selector) and [tier defaults](docs/toggles.md#profiles-and-automatic-admission).
- The pair uses direct USB4 for tensor parallelism (TP2) or a layer pipeline depending on the engine ([pair](docs/pair.md)).
- Every default-on lever has an off switch, and its evidence is recorded ([optimizations](docs/optimizations.md)).
- Adding a model: [docs/engine/adding-a-model.md](docs/engine/adding-a-model.md).
- Map of the shared cores and which model uses each: [docs/engine/shared-cores.md](docs/engine/shared-cores.md).
- Native low-bit weight format for Strix Halo: [rot-lut4 / rot-lut6](docs/formats/rot-lut.md) (rotated rows, per-matrix
  level table, quarter-octave tiers, checkpoint-bound packs). Pack tools, kernels and opt-in engine bindings are in
  place; the quality gate is pending.

## Documentation

| Topic | Docs |
|---|---|
| Start | [getting started](docs/getting-started/README.md) · [engine reference](docs/getting-started/engine-reference.md) · [reproduce](docs/reproduce.md) |
| Models | [Qwen4](docs/models/qwen4-35b-a3b.md) · [Inkling 2 Mini](docs/models/inkling2-mini/README.md) · [ERNIE](docs/models/ernie-5.5-flash-preview/device-pair.md) · [Qwen Flash-Next](docs/models/qwen3.8/README.md) · [Qwen 27B](docs/models/qwen3.8-27b/README.md) · [Hy4-flash](docs/models/hy4-flash/README.md) · [DeepSeek](docs/models/deepseek-v4.1/README.md) · [MiniMax](docs/models/minimax-m3.1/README.md) · [GLM](docs/models/glm-5.3/README.md) · [Nemotron](docs/models/nemotron-3.5-bolt-e4b/README.md) · [MiniMax H3](docs/models/minimax-h3/README.md) · [families](docs/models/model-families.md) |
| Pair and serving | [pair](docs/pair.md) · [router](docs/router.md) · [two-node inference](docs/engine/serve/two-node.md) · [pair setup](docs/pair-setup.md) · [serving](docs/serving.md) · [discrete GPU](docs/discrete-gpu.md) |
| Weight formats | [rot-lut4 / rot-lut6](docs/formats/rot-lut.md) · [weight formats](docs/engine/weight-formats.md) · [trellis (EXL3) codec](docs/engine/kernels/trellis-codec.md) · [calibrated low-bit packs](docs/engine/lowbit-calibration.md) |
| Switches | [toggles](docs/toggles.md) · [optimizations](docs/optimizations.md) ([JSON](docs/optimizations.json)) |
| Numbers | [performance](docs/performance.md) · [measured gains](docs/measured-gains.md) · [methodology](docs/methodology.md) |
| Internals | [architecture](docs/architecture/README.md) · [shared cores](docs/engine/shared-cores.md) · [decision register](docs/decisions/decision-register.md) · [implementation status](docs/reference/implementation-status.md) · [sources](docs/reference/sources-ledger.md) |
| Index | [full documentation index](docs/README.md) · [AGENTS.md](AGENTS.md) |

<a id="related-repositories"></a>

## Related repositories

- [strix-halo-usb4-driver](https://github.com/hyukudan/strix-halo-usb4-driver): the Linux patch series that turns
  the Strix Halo USB4 controllers into the direct link between the two nodes.
- [strix-trellis](https://github.com/hyukudan/strix-trellis): the trellis-quantization (EXL3-style) library
  used for DeepSeek's dense weights and MiniMax inference.
- [TensorMeld](https://github.com/hyukudan/tensormeld): placement and routing across nodes and GPUs; its router
  serves the Qwen replicas.
- [tierstream](https://github.com/hyukudan/tierstream): tiered expert streaming across VRAM, pinned host memory
  and NVMe used by the standalone DeepSeek RTX route.

<a id="license"></a>

## License

The engine source is licensed under the **[Apache License 2.0](LICENSE)**, except the Linux kernel
module under `lab/direct_gpu_stream/kernel/`, which is **GPL-2.0-only** as Linux kernel code must be (its license
texts are kept in that directory). Code adopted from other projects keeps its original license and notices. Model
weights are distributed under their own licenses. **Built with MiniMax M3.1-Flash**; its model license
is non-commercial by default. Preserve model and conversion notices and review the applicable terms. Third-party references used for formats and model semantics are
listed with their licenses in [docs/reference/sources-ledger.md](docs/reference/sources-ledger.md).
