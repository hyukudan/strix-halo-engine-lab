# Prebuilt Download-and-Run Packages (Release Blueprint)

Actionable plan for shipping downloadable, zero-compile Strix packages across AMD HIP and NVIDIA CUDA.
For how to install or build today's packages, see [docs/install.md](../install.md).

## Target release matrix

| Target | Architecture | Formats | Contents | Qualification |
|---|---|---|---|---|
| **Linux HIP** | `gfx1151` (AMD Strix Halo) | `.deb`, `.rpm`, `.tar.gz` | `strix-core` (`strix`, `strix-serve`, `strix-router`, registry) + `strix-tools` + `strix-docs` + `strix-hip` | Qualified on `gfx1151` |
| **Linux CUDA** | `sm_120a` (`120`, NVIDIA RTX Blackwell) | `.deb`, `.rpm`, `.tar.gz` | `strix-core` + `strix-tools` + `strix-docs` + `strix-cuda` | Unqualified (compile-only today) |
| **Windows CUDA** | `sm_120a` (`120`, NVIDIA RTX Blackwell) | Single `.zip` (optional NSIS / WiX) | Unified `strix-cuda-<ver>-windows-x86_64.zip` merging Qwen + DS41 CUDA servers, `strix.exe`, `strix-serve.exe`, static `cudart`, and MSVC runtime DLLs | Qualified on Windows 11 + RTX PRO 6000 |

**Goal for Windows CUDA:** ship one download-and-run archive (`strix-cuda-<ver>-windows-x86_64.zip`)
combining the Qwen (`-DSTRIX_CUDA_QWEN_ONLY=ON`) and DeepSeek (`-DSTRIX_CUDA_DS41_ONLY=ON`) CUDA servers
so users do not have to choose a flavor before downloading, while keeping `qwen` and `ds41` standalone
builds and side-by-side installs supported.

## Exact current state on `main`

Verified against [.github/workflows/packages.yml](../../.github/workflows/packages.yml),
[packaging/StrixPackaging.cmake](../../packaging/StrixPackaging.cmake),
[packaging/StrixSupportMatrix.cmake](../../packaging/StrixSupportMatrix.cmake), and
[packaging/windows/package.cmd](../../packaging/windows/package.cmd):

- **Linux `host` (in CI):** `.github/workflows/packages.yml` (`linux-host`) builds `strix-core`, `strix-tools`, and
  `strix-docs` (`.deb`, `.rpm`, `.tar.gz` + `.sha256`) inside a digest-pinned `ubuntu:24.04` ABI-floor container.
  - `strix` CLI ships inside `strix-core` without `python3-numpy` (`python3-numpy` is only required by `strix-tools`).
  - `linux-host-clean-install` smoke-tests fresh installs on `ubuntu:24.04` (DEB + TGZ) and `debian:trixie` (DEB),
    including `/etc/strix/serve.toml` preservation across remove/reinstall.
- **Linux `hip` (in CI):** `linux-hip` builds `strix-hip` for `gfx1151` (`.deb`, `.rpm`, `.tar.gz` + `.sha256`) inside
  a digest-pinned `rocm/dev-ubuntu-24.04` container with `--rpath /opt/rocm/lib`, installs flat `/etc/strix/serve.toml`
  plus `/etc/strix/strix.env` and `strix.service`, and runs `packaging/smoke.sh` against the extracted archive.
- **Draft release automation (in CI):** on `v*` tag pushes, the `release` job runs `packaging/release-assets.sh` to
  aggregate `SHA256SUMS` and `release-notes.md`, then creates a **draft** GitHub release for manual review.
- **Linux `cuda` (not in CI):** `packaging/package.sh ... cuda-qwen --cuda-archs 120` configures and builds locally,
  but there is no `linux-cuda` job in `.github/workflows/packages.yml` and no Linux RTX qualification yet.
- **Windows `cuda` (not in CI, unified bundle + side-by-side install ready):** built manually via
  `packaging/windows/package.cmd` in standalone (`qwen`, `ds41`) or unified (`all` / `cuda-all`, combining both
  ZIPs via `packaging/windows/merge-bundle.ps1` into `strix-cuda-<ver>-windows-x86_64.zip` + `.sha256`) modes.
  `packaging/windows/install.ps1` installs either the unified archive or both standalone `qwen` and `ds41` ZIPs
  side-by-side into one `-Prefix` (SHA-256 check on unowned colliding files, merging `share/strix/support/`
  manifests, preserving HTTP-capable `server.json`, and keeping `install-manifest.json` uninstall safety).
  Static `cudart` and MSVC runtime DLLs are bundled, and single-GPU startup no longer requires `devices.toml`.
- **Containers:** zero `Dockerfile`s exist in the repository today; no GHCR images are published.

## Checklist before tagging a public download-and-run release

- [x] **Unify Windows CUDA bundle & side-by-side install:** `packaging/windows/package.cmd BUILD_DIR all`
  (via `packaging/windows/merge-bundle.ps1`) produces one unified `strix-cuda-<ver>-windows-x86_64.zip`
  combining `qwen` and `ds41` CUDA servers, `strix.exe`, static `cudart`, and MSVC runtime DLLs;
  `packaging/windows/install.ps1` also merges standalone `qwen` and `ds41` installs cleanly into one prefix
  with uninstall manifest safety. (Follow-up: update `docs/install.md` to drop the obsolete single-GPU
  `devices.toml` note.)
- [ ] **Add Windows & Linux CUDA CI jobs:** wire automated `windows-cuda` (`sm_120a`) and `linux-cuda` (`sm_120a`)
  build + artifact upload jobs into `.github/workflows/packages.yml` (hosted or self-hosted runners with CUDA 13.0).
- [ ] **Clean VM / container smoke tests:**
  - Linux: extend `linux-host-clean-install` to test `strix-hip` and `strix-cuda` package install, `strix doctor`,
    `strix-skeleton-serve /health`, upgrade, and removal in clean containers.
  - Windows: extract the unified ZIP on a clean Windows 11 VM (NVIDIA driver only, no Visual Studio or CUDA Toolkit)
    and verify `smoke.ps1`, `strix doctor`, and `/health` = 200.
- [ ] **Checksums & release notes:** ensure `packaging/release-assets.sh` includes all Linux (`host`, `hip`, `cuda`)
  and Windows (`cuda`) artifacts in one `SHA256SUMS` file, verify `build-<flavor>.txt` receipts with `--require-tag`,
  and publish concise release notes (qualified vs. unqualified targets, minimum ROCm/NVIDIA driver versions, and
  `strix pull --plan` model instructions).
- [ ] **Optional GHCR runtime containers:** add minimal `Dockerfile`s (`rocm` for Linux HIP, `cuda` for Linux CUDA)
  and publish digest-pinned images (`ghcr.io/hyukudan/strix:{hip,cuda}-<ver>`) once the native packages above pass
  clean-install smoke tests.
