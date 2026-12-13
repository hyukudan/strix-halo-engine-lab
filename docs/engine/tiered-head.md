# Tiered Hadamard-32 screened head

`STRIX_TIERED_HEAD=1` opts into `tiered-h32-3g32-1g256-a8@1` at load time.
Unset or `STRIX_TIERED_HEAD=0` keeps the incumbent route.
`STRIX_SCREENED_HEAD=0` also disables this trait. Rebuild the resident or
restart the process after changing these settings. No tier enables it by default.

## Binding and output

The [plan](../../include/strix/core/tiered_head_plan.hpp) borrows the native
image. Keep it immutable, including native pitch, row order and arithmetic.
A caller can supply a list of frequent token IDs in any order. Otherwise the
first 16,384 IDs are hot, clipped to vocabulary size. This prefix is a heuristic.
The default proposal count is 128, configurable up to 256 through `Options`.
Neither frequency nor measured recall enters the proof.

| Operand | HIP order | CUDA order |
|---|---|---|
| BF16 | 16 consecutive products per lane per chunk | 8, using the dense build's FMA setting |
| FP16, Q4_K | 16 | 8 |
| Q8_0 | 16 or the prefetch form with eight independent sums | one scaled 32-code dot per block |

The FP32 lane reduction visits distances 16, 8, 4, 2, 1. Prefetch also
reduces the eight leaf sums at distances 4, 2, 1 after the lane tree.
A different reduction, input rounding, epilogue or replacement weight image
requires separate admission. The optional BF16-round then softcap epilogue
checks the order of every adjacent finite BF16 pair with the bound backend's
own function before use. Raw heads skip this check.

The shared HIP and CUDA BF16 screened residents can use this trait for
ordinary greedy enqueues. CUDA retains the incumbent plane for five-stage
programs and runner-up requests and accounts for both allocations.
The HIP serving and known-window plain Q8_0 prefetch paths use widened BF16
inputs and the eight-leaf order. Other bound head images, incompatible
arithmetic, packed candidate heads, hinge transforms and callers needing
complete logits keep their own routes. Availability of an operand in the
catalog does not qualify every family or serving configuration.

Each device launch accepts 1 through 16 activation rows. A resident may
split larger greedy batches. One stream owns the workspace. Each lane's
`Receipt` records the native winner, reason, maximum omitted upper bound,
number refined and number of live logits. After a successful certificate,
the first M logits at lane stride V use the M explicit token IDs. After
replay, all V logits are in vocabulary order. The selected set need not
be sorted. Never read an unused slot or treat a proposal as a logit.
`Resident::stats(stream)` synchronizes explicitly and counts the greedy
decisions executed on device, including graph replays. Low-level callers
can account for individual receipts with `Stats::record`.

## Proposal and error envelope

Let H denote the block diagonal Sylvester transform with 32 columns per
block. It is symmetric and H² = 32 I. The packed row q approximates Hw/32.
Hot groups use three bit planes with coefficients ±1, ±2, ±4 and one BF16
scale per 32 values. Cold groups use a sign and one BF16 scale per 256.
The cold scale is the mean absolute value. Hot fitting alternates assignment
to the nearest odd level and a least-squares scale update. Residuals use
the stored scale. Four consecutive masks occupy a 128-bit vector and
adjacent tokens occupy adjacent vectors within each plane.

The query uses FP32 butterflies and signed eight-bit quantization per 32.
For a sign mask B and integer activation a, the integer dot is
`2 sum(a[j] where B[j]) - sum(a)`. Eight masked popcounts, with a negative
high bit, compute the first sum. The integer results, including the weighted
sum over hot planes, fit exactly in FP32 before applying scales.

Write W = ||w||, Q = ||Hq||, D = ||w − Hq||, X = ||x|| and
E = ||fl(Hx) − a|| / √32, with a now denoting the scaled activation.
The triangle inequality and Cauchy–Schwarz bound the real residual by
D X + Q E plus the butterfly rounding error. Packing computes
D = √32 ||Hw/32 − q|| and Q = √32 ||q|| in binary64.

For width n ≤ 16,384, u = 2⁻²⁴ and g = 2nu/(1 − 2nu), store two
outward-rounded FP32 radii

```text
A = D + 4g (W + Q)
B = Q (1 + 4g)
margin = (A X_measured + B E_measured) × 1.00001 + 2⁻⁹⁰
upper = nextUp(proposal + margin)
```

The rounding budget assumes IEEE round-to-nearest, the declared product
order and no fast math. Each normalized butterfly stage is an isometry
followed by rounding, so five stages cost at most γ(5) X in normalized
norm, where γ(k) = ku/(1 − ku). The native dot costs at most g W X,
including the block scale in Q8_0. The scaled proposal sums at most n/32
terms with one rounded scale product each, so its error is bounded by
γ(n/32 + 1) Q ((1 + γ(5)) X + E). Each measured norm uses at most
n/32 accumulated squares, five reduction levels and a square root.
E also includes a rounded fused subtraction. Their relative deficits
are below g for n ≥ 32. Using D ≤ W + Q, the 4g terms cover these
deficits, the two dot errors, transform rounding and binary64 packing
error even when D vanishes. The final multiplier covers FP32 margin
evaluation. Zeros are admitted. Nonzero weight magnitudes must lie in
[2⁻⁶⁰, 2³²] and activation magnitudes in [2⁻³², 2³²]. These guards
bound intermediates and keep nonzero group scales normal. The absolute
floor covers tiny rounded terms. An unsafe weight declines packing and
an unsafe activation replays the full native head for that lane.

## Certification

Two radix selections retain the best M proposals by descending score and
ascending original token ID. The merge takes the maximum of all discarded
upper bounds from both stages. The exact pass gathers native rows by
original ID. For greedy selection require the maximum omitted bound to
be **strictly below** the exact winner. An omitted equal score might win
by ID. Raw top-k also requires a strict gap at rank k. Rescoring every
row trivially covers all ranks.

For positive temperature, compare normalized offsets using the shared
sampler's FP64 subtraction and division. Omitted rows must fall strictly
below the sampler's cutoff or strictly below the retained top-k boundary.
Top-p alone cannot discard an uncertain tail because its mass affects
normalization. Inconclusive lanes rerun all native rows before sampling.
Use the shared sampler on native logits and original IDs. Its summation
order and tie rule then reproduce the same discrete distribution (zero
total variation). This contract applies to that sampler and the same
native identity. Policies that alter logits or require full scores must
run on the full head.

## Cost and qualification

For aligned widths the logical payload is 3.5 bits/weight hot and 1.0625
cold. Add eight bytes per row for radii, four more with a permutation,
and the native candidate rows. Replay reads the full head in addition.
These are storage and logical read counts. Device traffic also depends
on query tiling, workspace, cache behavior and selection. A correct
shortlist can still require replay because the bound covers every possible
direction of the residual. No speed or model-wide recall threshold follows
from the payload ratio.

Run `strix-tiered-head-tests` for host checks and add `--extended` for the
larger correlated and independent synthetic sets. The no-model device
fixtures are `strix-hip-tiered-head-test` and `cuda_core_tiered_head_test`.
Before changing a production default, compare native tokens and logit
bits per admitted route and measure complete workloads with certificate
and fallback counts, including verification and graph replay.
