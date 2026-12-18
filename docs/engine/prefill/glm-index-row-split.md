# GLM selected-index row split

The TP2 sequence-parallel prefill schedule `glm-pf-idx-row-split-v2`
(channel wire plan v2) is ON by default under `--profile exact`, `fast` and
`turbo`: it is EXACT (bitwise) and changes only row ownership and byte-copy
gathering. `STRIX_GLM_PF_IDX_SPLIT=0` restores replicated selection; when the
switch is unset, `--baseline`, `STRIX_GLM_BASELINE=1` and `STRIX_BASELINE=1`
also restore it. An explicit value always wins.
The process caches the switch; restart to change it. The route fingerprint
and channel plan include the requested schedule, rejecting mixed-rank settings.

Cache append and index projections remain replicated. Each rank selects its
own contiguous half of the query rows. The shared selected-row codec sends
lists in their original order, followed by counts, with equal padded row counts
in both directions. Capacity at most 65536 uses unsigned 16-bit indices and
counts; larger capacities retain unsigned 32-bit words. Wire width is bounded
by both the maximum selection size and the visible token count. The pack
initializes unused columns and the odd padding row without a separate buffer
clear. Unpack checks counts, capacity and causal index bounds before storing
live entries. Unused destination entries are not attention operands.

After posting the exchange, the compute stream runs attention on its local
rows, waits for peer unpack, then runs attention on peer rows. Query, list,
count and output origins move together; attention window scratch is reused in
stream order. The output projection still consumes the complete row image.

Identity selections use local replicated selection and no index collective.
Multiple slot runs in a tile, missing sequence-parallel hooks and sharded KV
retain the replicated route. A tile whose low half would use a different
bounded-selector window schedule also retains replicated selection.

## Qualification

Class EXACT. Same-build OFF/ON runs on the two-rank pair (2x gfx1151) gave
identical tokens, logits and state on the admitted route. Complete-workload
prefill timing on the same pair measured a gain of
+0.76 % with EXL3 weights and +1.09 % with the `fast_i4` weights.
Host codec roundtrips and offline compiler checks (`tests/glm_seqpar_cpu_tests.cpp`,
`tests/selected_row_split_cpu_tests.cpp`) cover the wire layout, order and
bounds. A change to the wire plan, selector schedule or admission rules
needs the same OFF/ON identity check, including odd tiles, selector
boundaries, prefix restores and grouped prompts.
