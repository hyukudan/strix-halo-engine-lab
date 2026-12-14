# CUDA paired query rows

`STRIX_CUDA_ROWGROUP_PAIRED=1` selects the two-warp schedule for a four-row
BF16 rowgroup with eight heads per KV head and head dimension 256. The default,
`0`, single-row calls and other geometries keep the one-warp-per-row schedule.
Restart before changing this cached setting or capturing a new graph.

This control only changes the schedule of an already selected rowgroup MMA
operation. It cannot enable MMA in the scalar EXACT path. The bitwise reference
is the same BF16 rowgroup operation with pairing off.

Two warps stage one query image, compute the same QK fragments and own disjoint
128-feature output bands. The low and high halves of the ballot select keys
independently for each query. A row absent from a 16-key chunk keeps its running
maximum, normalization sum and output bits. The union, key order, duplicate
handling, probability rounding, value pitch and output gate are unchanged.

### Choosing a comparison

Count chunks where both rows of a pair are active and chunks where just one is
active with `PairOverlap` on the completed union masks outside timing. Two active
rows cost 96 instead of 128 MMA instructions per pair. A single active row costs
96 instead of 64. Use pairing for comparison only when the first count exceeds
the second. The explicit switch forces the schedule without reading masks back
during dispatch. The counts alone establish no latency improvement.

Run `strix-qsa-launch-plan-tests` for ownership and host replay with supplied scores.
For offline inspection, pass the frozen fixture object to
`tests/cuda_core/attn_rowgroup_sass_test.py` and add `--paired-object` for each
eight-head production object or cubin. Check the paired entry in the verbose
ptxas report for zero frame bytes, spill stores and spill loads.
Build with `STRIX_QWEN_CUDA_SHAPES=ON` and run the eight-head target
`qwen_qsa_rowgroup_test-qwen4-35b --binding-exact` with the switch both off
and on. It compares the graph output and complete union workspace with the
one-warp-per-row launch, including a partial tile and
a repeated selection. Native parity and workload timing are required before
changing the default.
