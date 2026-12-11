# Getting started: requirements, build and run

[English](README.md) · [Español](README.es.md) · [Main README](../../README.md)

Choose a model and backend in the [model catalog](../models/README.md) and check
route availability in the [support matrix](../support-matrix.md). Install a
[published package](../install.md) for your platform or build from source below.
Use the [launcher reference](strix-cli.md) to inspect a model, plan device
placement or preview a command. The [engine reference](engine-reference.md)
covers native arguments and CMake options.

<a id="what-you-need"></a>

## What you need

These are example configurations. For Qwen4 on one node, see the
[Q4_K target and sidecar](../models/qwen4-35b-a3b.md#prepare-a-q4_k-target).
For other models, use the requirements in their guides.

| Requirement | Qwen3.8-Flash-Next | DeepSeek V4.1 Flash |
|---|---|---|
| **Machines** | one Strix Halo (`gfx1151`) with **128 GB** | two Strix Halo with 128 GB each, two direct USB4 cables, the [USB4 driver series](https://github.com/hyukudan/strix-halo-usb4-driver); optionally a CUDA PC with an RTX PRO 6000 |
| **OS / GPU stack** | Linux, ROCm/HIP (tested with ROCm core 10.1 under `/opt/rocm/core-10.1`) | same; CUDA for the optional RTX parts |
| **Model files** | UD-Q4_K_XL GGUF (~111 GB) + Q8_0 MTP sidecar | the 2-bit expert GGUF, the 6.5-bit dense overlay, the trellis packs and the DSpark drafter ([docs/models/deepseek-v4.1/production-defaults.md](../models/deepseek-v4.1/production-defaults.md#production-identity-environment-of-both-ranks)) |
| **Build tools** | CMake >= 3.24, Ninja, a C++20 compiler, OpenSSL development headers if enabling accelerated SHA-256 | same |

MiniMax needs its admitted EXL3 3.06-bpw directory and compatible local draft assets for DSpark;
GLM needs its EXL3 4.05-bpw directory and native MTP assets. Both use two Linux Strix Halo ranks
with the USB4 driver and trellis library. Standalone RTX needs Windows WDDM, CUDA, the admitted
Q2/Q8 model and receipt/state/reference assets. Model manifests, conversion provenance and required
notices are listed in [models and provenance](../reproduce.md#models-and-provenance).

Kernel/IOMMU settings belong to the machine owner. Keep USB4 controllers translated; never disable
IOMMU for speed. Record the running kernel and `amdgpu.iommu_perfopt` in timing receipts and compare
PerfOpt on/off only on the same kernel.

The command-line tools take token IDs; the HTTP servers carry the models' own tokenizers and chat templates.

<a id="build"></a>

## Build

The commands below assume Linux and `gfx1151`. Set `ROCM_PREFIX` to your HIP
toolchain; the example path is the tested ROCm 10.1 layout. Install the OpenSSL
development package for `STRIX_USE_OPENSSL_SHA256=ON`, or set it to `OFF` to use bundled hashing.

Single-config generators (such as Ninja) default to `Release` when `CMAKE_BUILD_TYPE`
is empty or omitted, including the standalone CUDA build. An explicit build type is
preserved. Multi-config generators keep their configuration selection (`--config Release`).

```sh
ROCM_PREFIX=/opt/rocm/core-10.1
export PATH="$ROCM_PREFIX/bin:$PATH"
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_HIP_ARCHITECTURES=gfx1151 \
  -DCMAKE_HIP_COMPILER="$ROCM_PREFIX/bin/amdclang++" \
  -DSTRIX_ENABLE_HIP_RUNTIME=ON \
  -DSTRIX_ENABLE_EXPERIMENTAL_Q4K_A8_RUNTIME=ON \
  -DSTRIX_BUILD_EXPERIMENTAL_Q4K_A8_PROBE=ON \
  -DSTRIX_USE_OPENSSL_SHA256=ON \
  -DBUILD_TESTING=ON
ninja -C build strix-tokenize strix-hip-decode-token strix-serve
ninja -C build strix-deepseek41-rank strix-deepseek41-serve   # DeepSeek (family module, STRIX_FAMILY_DEEPSEEK41=ON by default)
```

MiniMax and GLM also need the adopted trellis headers and archive. After the common HIP configuration,
use a relative `TRELLIS` checkout containing `include/strix_trellis.h` and
`build-qualification-v03/libstrix_trellis.a`:

```sh
cmake -S . -B build -DSTRIX_FAMILY_MINIMAX=ON -DSTRIX_MINIMAX_TRELLIS_DIR=TRELLIS
ninja -C build strix-minimax-rank strix-minimax-serve
cmake -S . -B build -DSTRIX_FAMILY_GLM5=ON -DSTRIX_GLM5_TRELLIS_DIR=TRELLIS
ninja -C build strix-glm5-rank
```

DeepSeek production trellis API/library settings and the complete per-engine build instructions are in
[Build each engine](../reproduce.md#build-each-engine). Configure and build both ranks identically.
MiniMax and GLM family targets require these build options even though their execution defaults are fast.

The HIP device gate isolates the SDK's empty GCC-host `__noinline__` macro before
including further standard-library headers. This avoids a collision with the
`[[__gnu__::__noinline__]]` attribute used by libstdc++ 16 through `<chrono>` and
`<format>`; no ROCm header edits or warning suppression are needed. With HIP and
`BUILD_TESTING=ON`, build `strix-hip-host-header-tests` and run
`ctest --test-dir build -R '^strix-hip-host-header-tests$' --output-on-failure` for
the host-only regression (no GPU or model required).

The CUDA parts for the RTX PRO build separately with `-DSTRIX_ENABLE_CUDA_DS41=ON`. `ctest --test-dir build` runs
the host and device tests (many device tests need the GPU and the model files). All CMake options are listed in
[docs/getting-started/engine-reference.md](engine-reference.md#build-options).

## Prepare token IDs

Save plain prompt text in `prompt.txt`, then tokenize it with the same GGUF you
will use for generation. The tokenizer emits commas, and the Qwen
`--prompt-ids` reader expects whitespace. Use `strix-tokenize` from the package
if you installed it.

```sh
./build/strix-tokenize MODEL.gguf plain prompt.txt | tr ',' ' ' > prompt.ids
```

For HTTP calibration, run the same command with `calibration.txt` and write
`calibration.ids`. Qwen's automatic MTP startup requires at least 17 IDs
(`wc -w < calibration.ids`). Add more representative text if the count is short.

<a id="run"></a>

## Run

Start with the plain command for the selected engine: production optimizations are on by default when their model,
shape, resource and reference guards pass, and `--print-effective-config` (standalone RTX: `--print-config`) shows the
resolved configuration before any device work ([defaults and off switches](../methodology.md#defaults-and-off-switches)).
See [profile defaults](../toggles.md#profiles-and-automatic-admission) for differences
between TOML presets and native entry points. Launch arguments and assets are model-specific.

- [Qwen4-35B-A3B](../models/qwen4-35b-a3b.md): build the Q4_K pack, generate from the
  [CLI](../models/qwen4-35b-a3b.md#generate-from-the-cli), or
  [start HTTP](../models/qwen4-35b-a3b.md#start-http) with the pinned 1207 sidecar.

- [Qwen3.8-Flash-Next](../models/qwen3.8/README.md#qwen-recommended-command): one node; `--profile`,
  [long context and YaRN](../models/qwen3.8/README.md#qwen-long-context), prefix cache, HTTP server.
- [DeepSeek V4.1 Flash pair](../models/deepseek-v4.1/README.md#deepseek-pair) and
  [standalone RTX](../models/deepseek-v4.1/README.md#deepseek-standalone-rtx); RTX + pair:
  [pipeline stages](../models/deepseek-v4.1/pipeline-stages.md).
- [MiniMax M3.1 Flash pair](../models/minimax-m3.1/README.md#minimax-pair).
- [GLM-5.3 Flash pair](../models/glm-5.3/README.md#glm-pair) and [GLM on one RTX PRO 6000](../../src/cuda/models/glm/README.md).
- [Nemotron 3.5 Bolt E4B](../models/nemotron-3.5-bolt-e4b/README.md#build-and-run) (opt-in build).
- [Inkling 2 Mini](../models/inkling2-mini/README.md) and [ERNIE 5.5 Flash Preview](../models/ernie-5.5-flash-preview/device-pair.md): generation and HTTP guides.
- [Hy4-flash](../models/hy4-flash/README.md#serving-routes): experimental HIP HTTP on one node, a layer pair or TP2.
- Exposing the servers, authentication and limits: [serving](../serving.md#exposing-the-servers).
