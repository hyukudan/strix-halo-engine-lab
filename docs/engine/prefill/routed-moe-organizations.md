# Routed MoE candidate organizations

The DA16 partial-batch tiers and 64-column register tile retain separate,
default-OFF controls. Their presence in one build does not qualify either
organization or their composition for production.

| Control | Request | Fallback |
|---|---|---|
| `STRIX_QPF2K_MOE_TIERS` | `1`: padded narrow tier; `2`: compact narrow tier | Unset or `0`: incumbent batches |
| `STRIX_QPF2K_MOE_DOWN_LDS_EPI` | `1`: coalesced down stores through LDS | Unset or `0`: incumbent stores; unaligned views retain scalar stores |
| `STRIX_QPF2K_MOE_TILE64` | `1`: wider register tile for eligible complete batches | Unset or `0`: incumbent register tile |
| `STRIX_QPF2K_MOE_UNPIN` | `1`: core2 Q8_0/Q5_1 down values pinned to 8 waves per SIMD (tune 82) run the same body with the default launch bounds | Unset or `0`: pinned kernels |

The tier organization takes precedence over the wider register tile. When no
tier split is admitted, an admitted LDS epilogue also takes precedence over the
wider tile. A declined tile request prints its reason once. This selection
preserves the separately gated transaction; it does not combine their proposed
gains. An unsupported LDS view can still admit the tile under its existing
guards. The wider tile retains its baseline and GSQ-OFF restrictions.

`STRIX_QPF2K_MOE_UNPIN` is an EXACT register-allocation A/B for the opt-in core2
down (`STRIX_QPF2K_MOE`): one body, so the bits are unchanged. The pin
(`prefill_core2_min_waves`, at most 192 VGPRs) is reachable in WGP mode, but the
deeper prefetch, whole-plane and 256-row values spill under it. The unpinned twin
trades residency for no scratch. Values that fit the pin (Q5_1 at 3, 7, 17, 641)
only lose residency. It prints `qpf2k-moe core2 down unpinned` once, and
`STRIX_INTPREFILL_RESOURCES=1` reports `down_q80_core2_unpinned` /
`down_q51_core2_unpinned`. The unpinned twin is built only by clang 23 or later
([`src/core/register_schedule.hpp`](../../../src/core/register_schedule.hpp)): clang 22
spills it more than the pinned kernel, so there the request prints
`qpf2k-moe core2 down unpinned declined` once and runs the pinned kernel (same bits).

The listed-batch selector and private remainder instantiation tag occupy
separate template parameters. Incumbent entry points use neither; list kernels
use the selector and tag 2, and the wider tile's remainder uses tag 1. The
private tag is propagated through the projection body so remainder compilation
cannot silently reuse the incumbent helper instantiation.

Both fixture timing interfaces use the same three stream event boundaries:
before counter clearing, after all gate/up producers, and after all down
producers. Events are absent in ordinary execution. Every completed DA16 path,
including the wider tile and tier lists, records the down boundary when requested.

Build `strix-hip-moe-wmma-prefill-tests` with the existing HIP probe option.
The `tiers` and `tile64` byte suites test each organization separately. The
`tiers-coexist` mode repeats the tier byte suite with simultaneous wider-tile
requests and checks that admitted tier/LDS paths retain precedence. It compares
producer bytes, certificates and ordered merge/commit/finish output against the
incumbent transaction. It does not establish the speed of a jointly optimized
organization. The existing `tiersbench` and `tile64time` modes remain isolated
from the other candidate's environment controls.

Qualification still requires the compiler/resource gates, incumbent machine-code
comparison, complete native byte gates and interleaved complete-call timing.
Select a qualified organization by the actual batch regime; a geometric mean
cannot justify a regression in a particular regime. No timing improvement or
default change is claimed here.

## CUDA CSR duplicate counts

`STRIX_CUDA_CSR_SKIP_DUP_SCAN=1` replaces the serial scan in the single-block
prefill builder with one warp per expert. Each lane compares a row with its
predecessor within the expert, including across 32-row boundaries. The warp
counts run starts to preserve the duplicate total and unique-row histogram.
The CSR layout stays unchanged. Set `0` (default) and restart to restore the
serial path. Device identity and skewed-route timing remain unqualified.

## CUDA ordered commit and HC injection

`STRIX_CUDA_MOE_COMMIT_INJECT=1` opts into a feature-owned prefill epilogue.
Unset or `0` keeps separate commit, combine and injection launches. The
binding requires a full padded block, FP32 slots and distinct contiguous BF16
activation buffers. Tiered gather, observed blocks, decode windows and their
sticky status and side-stream joins keep the separate launches.

The merge consumes each slot in ascending order with one FP32 FMA starting
from positive zero. It checks BF16 overflow before any block commits. On
success the epilogue rounds the routed value to BF16 and stores it. A failure
leaves the routed image intact. The epilogue uses the corresponding new or
retained word, adds shared first, rounds to BF16 again, and injects with one
FMA per HC stream and the original BF16 store. This bypasses the routed reload
and the private combined image. The retained routed store preserves the next
failed pass. The first bad row and an existing deferred error follow the
same publication rule on both paths.

`strix-moe-slot-merge-tests` checks both model geometries on the host. The
CUDA fixture `qwen_route_bf16_operator --commit-inject` compares the stream
and routed bytes, status, summary and deferred record without model assets.

## HIP Q4_K scale reuse

`STRIX_QPF2K_MOE_REUSE_SCALES=1` permits the 128-row tune 82 DA16 gate/up
projection to widen two FP16 header scales once per K256 block. All four K64
steps use those exact values. The per-group factors, short dequantization
certificate, FP32 fallback, K16 WMMA order, DA16 completion and down projection
are unchanged. This option only applies inside the existing FP16 operation
with header reuse and FP32 route slots. Other weight formats, alternative
projection schedules, scratch use or a reduction in resident blocks retain
the incumbent. Unset or `0` disables the option.

`strix-kquant-header-scales-test` covers all binary16 scale encodings and
dispatch guards. With the switch enabled, the HIP prefill fixture's
`decoded-scale-reuse` mode also requires production dispatch and checks
complete views through the down projection on partial and full batches.
Restart after changing either cached setting. Both schedules still require
native byte comparisons and workload measurements before default admission.
