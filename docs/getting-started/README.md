# Getting started

[English](README.md) · [Español](README.es.md) · [Main README](../../README.md)

Three steps from zero to local inference: **install or build**, **pull or locate a model**, and **run or serve**.
Check route availability in the [support matrix](../support-matrix.md) and CLI details in the
[CLI reference](strix-cli.md) and [engine reference](engine-reference.md).

## 1. Download or build

### Option A: Prebuilt packages

Install a release package from the [installation guide](../install.md) (see the
[prebuilt package blueprint](../releasing/prebuilt-packages.md) for current CI coverage and upcoming bundles):

- **Linux (`.deb` / `.rpm` / `.tar.gz`)**: `strix` and `strix-serve` ship in **`strix-core`** with no
  `python3-numpy` dependency (`python3-numpy` is only in `strix-tools` for `strix-bitcalc-cmp`).
  - `/etc/strix/serve.toml` uses flat root keys for `strix-serve --serve-config` (preview with
    `strix-serve --serve-config /etc/strix/serve.toml --print-serve-config`).
  - The default `strix.service` systemd unit reads `/etc/strix/strix.env` (`STRIX_MODEL`, `STRIX_SERVE_ARGS`)
    and does not read `serve.toml`.
- **Single discrete GPU (NVIDIA RTX / CUDA)**: works implicitly without `devices.toml` or a device UUID.
  See the [discrete GPU guide](../discrete-gpu.md) for backend and asset requirements.

<a id="what-you-need"></a>

### Requirements

| Target | Hardware / OS | Stack & tools |
|---|---|---|
| **1× Strix Halo (`gfx1151`)** | Linux, 128 GiB UMA | ROCm/HIP (tested with ROCm 10.1 at `/opt/rocm/core-10.1` or distro ROCm 7.1+), user in `render` and `video` groups (`/dev/kfd`, `/dev/dri`) |
| **2× Strix Halo pair** | Two Linux nodes, two direct USB4 cables | Same + [USB4 driver series](https://github.com/hyukudan/strix-halo-usb4-driver); `strix-trellis` for MiniMax / GLM |
| **1× NVIDIA RTX (`sm_120a`)** | Windows 11 (qualified) or Linux (compile-only) | NVIDIA driver with CUDA 13.0 support (no `devices.toml` needed for a single GPU) |
| **Source build** | Any of the above | CMake >= 3.24, Ninja, C++20 compiler, optional OpenSSL headers (`STRIX_USE_OPENSSL_SHA256=ON`) |

Keep USB4 controllers IOMMU-translated; never disable IOMMU for speed.

<a id="build"></a>

### Option B: Build from source (Linux HIP `gfx1151`)

Single-config generators (Ninja) default to `Release` when `CMAKE_BUILD_TYPE` is omitted.

```sh
ROCM_PREFIX=/opt/rocm/core-10.1
export PATH="$ROCM_PREFIX/bin:$PATH"
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_HIP_ARCHITECTURES=gfx1151 \
  -DCMAKE_HIP_COMPILER="$ROCM_PREFIX/bin/amdclang++" \
  -DSTRIX_ENABLE_HIP_RUNTIME=ON \
  -DSTRIX_ENABLE_EXPERIMENTAL_Q4K_A8_RUNTIME=ON \
  -DSTRIX_USE_OPENSSL_SHA256=ON \
  -DBUILD_TESTING=ON
ninja -C build strix strix-serve strix-tokenize strix-hip-decode-token
ninja -C build strix-deepseek41-rank strix-deepseek41-serve   # DeepSeek (STRIX_FAMILY_DEEPSEEK41=ON by default)
```

Verify your device environment and registered models before loading weights:

```sh
./build/strix doctor
./build/strix models list
```

For MiniMax/GLM (`-DSTRIX_FAMILY_MINIMAX=ON` / `-DSTRIX_FAMILY_GLM5=ON` with `TRELLIS`), CUDA
(`-DSTRIX_ENABLE_CUDA_DS41=ON`), and all CMake options, see [Build each engine](../reproduce.md#build-each-engine)
and [engine-reference.md](engine-reference.md#build-options).

---

## 2. Pull or locate a model

Inspect the pinned Hugging Face URLs, local store paths, resumable `.part` status, and SHA-256 checksums for any
registered model:

```sh
strix pull qwen4-35b-a3b --plan
```

> **Note:** `strix pull --plan` (alias `--dry-run`) works today to inspect pinned URLs, `.part` resume state, and
> SHA-256 expectations. The built-in network download backend is not wired yet (running `strix pull <model>` without
> `--plan` exits 2 with the target directory and URLs unless the files are already complete). Today, download or
> convert weights with `hf download` or place existing GGUF/pack files in a local folder (e.g.
> `/var/lib/strix/models/`). See the [model catalog](../models/README.md) for per-model conversion and checksums.

<a id="prepare-token-ids"></a>

### Tokenize a prompt (CLI runs only)

HTTP servers tokenize requests and apply chat templates automatically. For single-shot CLI runs, save plain text
in `prompt.txt` and tokenize it with the same GGUF you will serve (`--prompt-ids` accepts both comma-separated
`1,2,3` and space-separated `1 2 3` token IDs):

```sh
./build/strix-tokenize MODEL.gguf plain prompt.txt > prompt.ids
```

---

<a id="run"></a>

## 3. Run or serve

### HTTP server (zero-file MTP startup)

Start the OpenAI- and Ollama-compatible HTTP server with the built-in Web Dashboard at `http://127.0.0.1:8080/`
(and `/dashboard`). When `--prompt-ids` is omitted on HIP HTTP MTP routes (such as Qwen4 with its pinned sidecar),
startup automatically synthesizes a deterministic in-vocab calibration sequence — no `calibration.ids` file is
needed:

```sh
./build/strix-serve --model qwen4-35b-a3b --backend hip \
  --asset qwen4-35b-a3b-q4_k.gguf --bind 127.0.0.1 --port 8080
```

Query the running server:

```sh
curl -fsS http://127.0.0.1:8080/v1/capabilities
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Hello"}],"max_tokens":64}'
```

### Single-shot CLI generation

```sh
./build/strix run qwen4-35b-a3b --backend hip --asset qwen4-35b-a3b-q4_k.gguf \
  -- --prompt-ids prompt.ids --generate 64 --no-mtp
```

Drop `--no-mtp` (with at least 17 prompt IDs and the pinned sidecar) to enable speculative MTP decoding.

### Profiles and inspecting effective config

| Profile | Behavior |
|---|---|
| `exact` | Bitwise engine reference (Hy4 names its device reference `BASE`). |
| `fast` | Qualified optimizations that pass `gate v2` (`KL <= 0.02`, `Top-1 >= 93%`, `ΔNLL <= 0.01`). |
| `turbo` | `fast` plus additional levers that pass the `turbo` gate (`KL <= 0.12`, `Top-1 >= 85%`, `ΔNLL <= 0.06`). |

Pass `--print-effective-config` (or its alias `--print-config`) before `--` on `strix run` / `strix-serve` (or
directly on native binaries) to print the resolved profile, weights, KV policy, and drafter before any device work.
See [profile defaults](../toggles.md#profiles-and-automatic-admission).

---

## What works out-of-the-box today vs. multi-node pair

| Scope | Status today | Notes |
|---|---|---|
| `strix doctor`, `strix models list`, `strix inspect`, `strix support` | Works out-of-the-box | Ships in `strix-core`; no GPU weights required. |
| `strix pull <model> --plan` | Works out-of-the-box | Prints pinned HF URLs, `.part` resume status, and SHA-256. Network download backend pending. |
| Single-node HIP (`1× Strix Halo`) | Works out-of-the-box | Zero-file HTTP MTP startup, built-in Web Dashboard, `--prompt-ids` commas or spaces. |
| Single discrete GPU (`1× RTX` CUDA) | Works out-of-the-box | Implicit single-GPU selection without `devices.toml` or UUID; see [discrete GPU guide](../discrete-gpu.md). |
| Multi-node pair (`usb4gpu` / `usb4auto`) | Requires pair setup | Needs 2× Strix Halo, direct USB4 cables, external [USB4 driver](https://github.com/hyukudan/strix-halo-usb4-driver), and per-rank launch ([pair setup](../pair-setup.md)). |

### Model guides

- [Qwen4-35B-A3B](../models/qwen4-35b-a3b.md) · [Qwen3.8-Flash-Next](../models/qwen3.8/README.md) · [Qwen3.8-27B](../models/qwen3.8-27b/README.md)
- [DeepSeek V4.1 Flash](../models/deepseek-v4.1/README.md) (pair & standalone RTX) · [MiniMax M3.1 Flash](../models/minimax-m3.1/README.md) · [GLM-5.3 Flash](../models/glm-5.3/README.md)
- [Nemotron 3.5 Bolt E4B](../models/nemotron-3.5-bolt-e4b/README.md) · [Inkling 2 Mini](../models/inkling2-mini/README.md) · [ERNIE 5.5 Flash Preview](../models/ernie-5.5-flash-preview/device-pair.md) · [Hy4-flash](../models/hy4-flash/README.md)
- Exposing servers, auth, and limits: [serving](../serving.md#exposing-the-servers)
