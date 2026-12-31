# Bounded sampling on the BF16 screened head

`STRIX_HEAD_SCREENED_SAMPLED=1` admits the experimental HIP
`enqueue_screened_sample` entry point. It defaults off. The switch alone
does not route generation to this entry point. Device qualification is pending.

Use one activation, a deterministic full-radius BF16 plane, a positive
softcap and exclusive scratch of `sample_layout(rows).bytes`. The output
borrows scratch until reuse. Read the device count and pair each token ID
with its transformed logit. Compaction order is unspecified. The sampler
must use original IDs for ties, summation order and keyed draws.

The two radix digits preserve all bits of the BF16-rounded lower endpoints.
The monotone softcap maps the selected endpoint to the k-th lower logit.
Offset comparisons use opposite bounds on the maximum and retain equality.
Top-p after top-k uses the same candidates. Without k, the screen retains
every row that could survive the sampler cutoff. Invalid bounds or excess
candidates cause a full rescore with identity IDs.
