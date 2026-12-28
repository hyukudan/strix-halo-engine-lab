#!/usr/bin/env bash
# Generate the checksum manifest and release notes in the downloaded package directory.
set -euo pipefail
export LC_ALL=C
shopt -s nullglob
cd "${1:?usage: release-assets.sh PACKAGE_DIR}"

packages=()
for component in core tools docs hip; do
    debs=(strix-"$component"_*.deb)
    rpms=(strix-"$component"-*.rpm)
    archives=(strix-"$component"-*.tar.gz)
    if (( ${#debs[@]} != 1 || ${#rpms[@]} != 1 || ${#archives[@]} != 1 )); then
        echo "Expected one DEB, RPM and tar.gz for strix-$component" >&2
        exit 1
    fi
    packages+=("${debs[@]}" "${rpms[@]}" "${archives[@]}")
done

cuda_debs=(strix-cuda_*.deb)
cuda_rpms=(strix-cuda-*.rpm)
cuda_archives=(strix-cuda-*.tar.gz)
if (( ${#cuda_debs[@]} > 0 || ${#cuda_rpms[@]} > 0 || ${#cuda_archives[@]} > 0 )); then
    if (( ${#cuda_debs[@]} != 1 || ${#cuda_rpms[@]} != 1 || ${#cuda_archives[@]} != 1 )); then
        echo "Expected one DEB, RPM and tar.gz for strix-cuda" >&2
        exit 1
    fi
    packages+=("${cuda_debs[@]}" "${cuda_rpms[@]}" "${cuda_archives[@]}")
fi

cuda_zips=(strix-cuda-*.zip)
if (( ${#cuda_zips[@]} > 0 )); then
    packages+=("${cuda_zips[@]}")
fi

assets=(strix-*.deb strix-*.rpm strix-*.tar.gz strix-*.zip)
if (( ${#assets[@]} != ${#packages[@]} )); then
    echo 'Unexpected package in release assets' >&2
    exit 1
fi

read_zip_cuda_archs() {
    if command -v unzip >/dev/null 2>&1; then
        unzip -p "$1" '*/share/strix/support/cuda-archs.txt' 2>/dev/null || true
    elif command -v python3 >/dev/null 2>&1; then
        python3 -c 'import sys, zipfile
with zipfile.ZipFile(sys.argv[1]) as zf:
    for n in zf.namelist():
        if n.endswith("/share/strix/support/cuda-archs.txt") or n == "share/strix/support/cuda-archs.txt":
            sys.stdout.write(zf.read(n).decode("utf-8", "replace"))' "$1" 2>/dev/null || true
    fi
}

hip_archive=(strix-hip-*.tar.gz)
archs=$(tar -xOzf "${hip_archive[0]}" --wildcards '*/share/strix/support/hip-archs.txt')
qualified=$(printf '%s\n' "$archs" | awk '/: qualified$/ { print "- HIP " $0 }')

cuda_archs_raw=""
if (( ${#cuda_archives[@]} == 1 )); then
    linux_cuda_archs=$(tar -xOzf "${cuda_archives[0]}" --wildcards '*/share/strix/support/cuda-archs.txt' 2>/dev/null || true)
    if [[ -n "$linux_cuda_archs" ]]; then
        cuda_archs_raw+="${linux_cuda_archs}"$'\n'
    fi
fi
if (( ${#cuda_zips[@]} > 0 )); then
    for z in "${cuda_zips[@]}"; do
        zip_cuda_archs=$(read_zip_cuda_archs "$z")
        if [[ -n "$zip_cuda_archs" ]]; then
            cuda_archs_raw+="${zip_cuda_archs}"$'\n'
        fi
    done
fi
if [[ -n "$cuda_archs_raw" ]]; then
    cuda_qualified=$(printf '%s' "$cuda_archs_raw" | awk '/: qualified$/ && !seen[$0]++ { print "- CUDA " $0 }')
    if [[ -n "$cuda_qualified" ]]; then
        qualified="${qualified:+$qualified$'\n'}$cuda_qualified"
    fi
fi
{
    echo '## Packages'
    printf -- '- `%s`\n' "${packages[@]}"
    if [[ -n "$qualified" ]]; then
        printf '\n## Qualified targets\n%s\n' "$qualified"
    fi
} >release-notes.md
sha256sum --binary -- "${packages[@]}" >SHA256SUMS
