#!/usr/bin/env bash
# Run after the build. The HIP container supplies a snapshot from each tree
# and does its own trim because the host runner need not have ccache installed.
set -euo pipefail
if (( $# == 0 )); then
    ccache --show-stats
    stats=$(ccache --print-stats)
    if [[ ${TRIM_CACHE:-true} == true ]]; then
        ccache --evict-older-than "$(( $(date +%s) - CCACHE_RUN_START + 60 ))s"
    fi
    directory=${CCACHE_DIR:?}
else
    directory=$1
    stats=$(cat "$2")
fi
bytes=$(du -sb "$directory" | cut -f1)
echo "Compiler cache size: $bytes bytes"
# ccache can briefly exceed its cleanup threshold. The two new host
# lanes have a hard publication limit as well as a local size target.
if [[ -n ${HOST_CACHE_LIMIT_BYTES:-} ]] && (( bytes > HOST_CACHE_LIMIT_BYTES )); then
    echo "Skipping oversized cache archive"
    exit 0
fi
# A restore match says nothing about compiler reuse. Do not copy an
# unchanged working set into a second immutable Actions archive.
writes=$(awk '$1 == "local_storage_write" { n += $2 } END { print n+0 }' <<< "$stats")
echo "Local cache writes: $writes"
if (( writes > 0 )); then
    echo "updated=true" >> "$GITHUB_OUTPUT"
fi
