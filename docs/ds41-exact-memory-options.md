# Exact memory options

Both options below are on by default (`=0` turns each off). They preserve stored values and the
arithmetic order; each was qualified exact and not slower on the two-node workload.

* `STRIX_DS41_ATTN_LDS_SWIZZLE` (default on, `=0` off): the HIP packed-attention kernels permute 16-byte LDS
  vectors with `slot ^ ((slot >> 3) & 1)`. This map is its own inverse. Stores and reads use
  the same map; dequantization, dot products, softmax, reductions and chunk combination keep
  their original order. This also applies to segmented launches. It permutes the f32 tiles only
  (the 4-heads-per-wave tile and the f16 kernels' f32 fallback tiles); `STRIX_DS41_ATTN_TILE_F16`
  still selects the tile form, and the window fold keeps the unpermuted kernels.
* `STRIX_DS41_ENGRAM_PAYLOAD_CACHE` (default on, `=0` off): the Linux host row reader keeps 264-byte Engram
  payloads in a per-reader CLOCK cache and deduplicates absolute offsets within each batch.
  The open descriptor owns file identity; model bytes must remain immutable for the reader's
  lifetime, as for resident weights. The cache never spans readers or model files.

The payload cache budget includes its fixed entries and hash index. The automatic limit is 1/64 of
`MemAvailable` capped at 256 MiB. `STRIX_DS41_ENGRAM_PAYLOAD_CACHE_MIB=0..8192` overrides the
budget up to available RAM. It does not enable the feature. Unavailable RAM information, invalid sizing, or
allocation failure disables the optional cache. Direct reads retain their existing aligned
page buffers; the cache stores only useful row payloads. Duplicate outputs are copied only
after every unique miss has completed successfully. Invalid row requests are rejected before
cache lookup.

`EngramRowReader::stats()` exposes unique hits, unique misses, within-batch duplicates,
payload and duplicate bytes served, requested read bytes, output bytes, capacity, occupied
entries, fixed storage bytes and evictions. An enabled reader also prints these counters at
destruction. Read bytes count bytes requested from the file API, not measured physical NVMe
traffic. Hits exclude within-batch duplicates. Failed batches may increase read counters but
do not populate the cache.

The CPU cache test checks direct-page crossings, aliases, eviction, invalid requests, bounded
storage and byte identity with caching off at multiple worker counts. The trace replay tool
accepts one request per line of comma-separated token ids, resets hash history between
requests, and checks every payload against an uncached reader. HIP attention tests check
the layout against the host semantics, including segmented calls, combine modes and A8.

## Native b17 experts on HIP (experimental)

Build with `STRIX_ENABLE_HIP_RUNTIME=ON`, `STRIX_FAMILY_DEEPSEEK41=ON` and
`STRIX_TIERSTREAM_DIR` pointing to a matching TierStream source tree with
`recipes/ds41_strix.hpp`, `recipes/ds41_strix_ep2.hpp` and the HIP device-gated API. Build TierStream with
`TS_HIP=ON` in its `build-hip` directory or specify the matching archive with
`-DSTRIX_TIERSTREAM_LIB=PATH`.

```sh
strix-deepseek41-serve MODEL.gguf --transport single \
  --native-experts PACK/desc.json --dspark DSPARK.gguf --dspark-window controller
```

The GGUF supplies the validated target, trunk and Engram. Its routed tensors
are skipped during upload. Use the same model revision for the immutable
descriptor and files. The execution identity hashes the descriptor text and
adds the rank for EP2.
Each of 40 layers has 384 units in router order, one b17 part per expert
containing gate, down and up. Other routed packs and expert TP are excluded.

For EP2, replace `--transport single` with `--transport usb4auto --rank R`
on each node, using ranks 0 and 1 and the same full descriptor. Rank 0 owns
experts 0 through 191 and rank 1 owns 192 through 383. Each rank holds 192 units per prefill
layer and budgets startup residency from available UMA. Decode reads the
rank-local union count back before exporting its device IDs.

The native route disables target graph capture. Decode processes a snapshot
of ready slots before waiting for misses. The controller prices marginal cold
experts using per-layer hits and cumulative bytes per read nanosecond.
Prefill defaults to automatic row admission. Each admitted piece holds one
layer across its MoE chunks and loads the next while current kernels finish.
Prompts larger than the admitted capacity require multiple pieces.
Explicit row and fixed-window settings remain available.

### Experimental window lookahead

Add a top-level descriptor entry `"x-lookahead": {"min_rows": 3, "priors": ["rank0.prior"]}`
to opt in. For EP2 supply two paths in rank order, relative to the descriptor.
Each file must be a validated token prior for that rank's sliced descriptor.
Omit `priors` to test prefix planning alone. Remove `x-lookahead` to restore
the original schedule. Reload after changing the descriptor.

Before layer zero, each rank hints the packed tokens for layers zero through
four. A warm-only placement uses a probability floor of 0.055 and at most
three copies per layer. With disk units the single table uses 0.12 for all
units. The copy cap is one per layer. File predictions use a separate pool
of five landing blocks with a lifetime of five layer tokens. The native
queue then caps **all** reads at two, including demand reads. This can
reduce demand concurrency.

For adaptive DSpark windows the planner estimates exposed wait per row
from the last layer observations. It cuts before the first eligible row
whose estimated wait exceeds cumulative survival times verification cost
per expected output token. Choose `min_rows` of 3 or 4 to protect that
many rows including the anchor. This prediction runs before packing.
The layer export API does not identify a new cold miss per row before
demand, so a surprise miss still waits and both ranks finish the agreed
batch. Fixed windows bypass this prediction. No device gain is established.

Qualification is pending. Run the synthetic reversed-slot HIP prefill test,
then compare tokens, logits and state with a contiguous b17 reference.
Recheck GGUF, K2/K1 and rot-lut identities separately before promotion.

### Native three-tier CUDA verification

The speculative chat loop estimates the next window's disk wait per row
from the preceding verify and uses the controller's conditional survival
probabilities. The first window has no estimate. A cut keeps at least
three rows including the anchor and can shorten a fixed draft proposal.
Use `--no-suffix-truncate` for the full proposal. Check `suffix_truncate`
in the tier plan and `suffix_dropped` per window. This decision precedes
route export and cannot detect an unexpected miss in the current window.

Provide `--winpf-prior FILE` for a descriptor-matched token prior through
layer four. Native file-tier runs with a prior request disk prefetch
unless disabled by `--no-disk-prefetch`. The default prior floor there is
0.12. Override it with `--winpf-prior-pmin`. Use `--no-winpf` to skip
window hints. A serial reader or zero landing capacity disables file
speculation. Inspect `landing_issued`, `landing_promoted`, `landing_late`
and `landing_dropped_full` separately from copy counts.

Native CUDA three-tier placement and HIP rank-local placement weight
layers 0–1, 2–14, 15–37 and 38–39 by 165, 130, 100 and 115 respectively.
The weights divide the admitted slots at startup. CUDA retains the seed
order within each layer and apportions pinned slots after resident slots.
HIP uses shared memory with no separate pinned expert tier. Runtime
eviction may change this distribution. Device qualification is pending.
