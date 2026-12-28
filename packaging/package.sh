#!/usr/bin/env bash
# Build and package one Linux release tree (docs/install.md).
#   packaging/package.sh BUILD_DIR host|hip|cuda-qwen|cuda-full [--hip-archs "gfx1151;gfx1201"] [--cuda-archs 120]
#                        [--rpath DIR] [--jobs N] [--generators "TGZ;DEB;RPM"] [--require-tag] [-- CMAKE_ARGS...]
# host: strix-core, strix-tools, strix-docs. hip: strix-hip (HIP targets from --hip-archs, default gfx1151; the
# package description and share/strix/support/build-hip.txt mark each one qualified or unqualified).
# cuda-qwen / cuda-full: strix-cuda (Linux CUDA, compiled only, not qualified). Only the packaged executables are built
# (CMAKE_SKIP_INSTALL_ALL_DEPENDENCY). Logs go to BUILD_DIR/*.log; the last lines list the packages.
# Wrap the whole command in the host's build-lane script when one is required (e.g. a shared build node).
set -euo pipefail
src=$(cd "$(dirname "$0")/.." && pwd)
[ $# -ge 2 ] || { sed -n '2,9p' "$0"; exit 2; }
build=$1 mode=$2; shift 2
hip_archs=gfx1151 cuda_archs=120 rpath="" jobs=$(nproc) generators="" require_tag=OFF extra=()
while [ $# -gt 0 ]; do
    case "$1" in
        --hip-archs) hip_archs=$2; shift 2 ;;
        --cuda-archs) cuda_archs=$2; shift 2 ;;
        --rpath) rpath=$2; shift 2 ;;
        --jobs) jobs=$2; shift 2 ;;
        --generators) generators=$2; shift 2 ;;
        --require-tag) require_tag=ON; shift ;;
        --) shift; extra=("$@"); break ;;
        *) echo "package.sh: unknown option $1" >&2; exit 2 ;;
    esac
done
common=(-G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/usr -DBUILD_TESTING=OFF -DSTRIX_PACKAGING=ON
    -DSTRIX_PACKAGE_REQUIRE_TAG=$require_tag -DCMAKE_SKIP_INSTALL_ALL_DEPENDENCY=ON -DSTRIX_LEGACY_MAINS=OFF
    "-DSTRIX_PACKAGE_INSTALL_RPATH=$rpath")
[ -n "$generators" ] && common+=("-DCPACK_GENERATOR=$generators")
case "$mode" in
    host) opts=(-DSTRIX_ENABLE_HIP_RUNTIME=OFF) ;;
    hip) opts=(-DSTRIX_ENABLE_HIP_RUNTIME=ON "-DSTRIX_HIP_ARCHS=$hip_archs" "-DCMAKE_HIP_ARCHITECTURES=$hip_archs") ;;
    cuda-qwen) opts=(-DSTRIX_CUDA_QWEN_ONLY=ON "-DCMAKE_CUDA_ARCHITECTURES=$cuda_archs") ;;
    cuda-full) opts=(-DSTRIX_CUDA_CORE=ON -DSTRIX_ENABLE_CUDA=ON -DSTRIX_ENABLE_CUDA_RUNTIME=ON
        -DSTRIX_FAMILY_NEMOTRON_CASCADE3=ON -DSTRIX_FAMILY_H3=ON -DSTRIX_MINIMAX_CUDA=OFF
        -DSTRIX_ENABLE_HIP_RUNTIME=OFF "-DCMAKE_CUDA_ARCHITECTURES=$cuda_archs") ;;
    *) echo "package.sh: mode is host, hip, cuda-qwen or cuda-full" >&2; exit 2 ;;
esac
mkdir -p "$build"
cmake -S "$src" -B "$build" "${common[@]}" "${opts[@]}" "${extra[@]}" >"$build/configure.log" 2>&1 ||
    { tail -n 20 "$build/configure.log"; exit 1; }
flavor=$mode
receipt="$build/packaging/build-$flavor.txt"
target_list=$(bash "$src/packaging/package-targets.sh" "$receipt" "$mode")
[ -n "$target_list" ] || { echo "package.sh: no packaged executables in $receipt" >&2; exit 1; }
mapfile -t targets <<< "$target_list"
cmake --build "$build" -j "$jobs" --target "${targets[@]}" >"$build/build.log" 2>&1 ||
    { grep -m 12 -E "error:|FAILED:" "$build/build.log" | cut -c1-300; tail -n 5 "$build/build.log"; exit 1; }
(cd "$build" && cpack >cpack.log 2>&1) || { tail -n 20 "$build/cpack.log"; exit 1; }
echo "package.sh: $mode built ${#targets[@]} executables"
ls -1 "$build"/strix-*.deb "$build"/strix-*.rpm "$build"/strix-*.tar.gz 2>/dev/null || true
